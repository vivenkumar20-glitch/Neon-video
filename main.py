"""CORD OS • a private, interaction-driven Discord desktop. Python 3.11+."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import sqlite3
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import discord
from discord import app_commands
from PIL import Image, ImageDraw

LOG = logging.getLogger("cord")
THEMES = {"Phosphor": 0x78D8A6, "Amber": 0xEAB76D, "Glacier": 0x93C9EC}
PAPERS = {"Linen": 0xD6C8AD, "Blueprint": 0x84AFDB, "Rose": 0xDBA8B4}
PAGE = 10
SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts(
 uid INTEGER PRIMARY KEY, theme TEXT NOT NULL DEFAULT 'Phosphor', notices INTEGER DEFAULT 1);
CREATE TABLE IF NOT EXISTS members(
 g INTEGER, uid INTEGER REFERENCES accounts ON DELETE CASCADE, name TEXT NOT NULL,
 bio TEXT DEFAULT '', interests TEXT DEFAULT '', status TEXT DEFAULT '', favorites TEXT DEFAULT '',
 skin TEXT DEFAULT 'Phosphor', public INTEGER DEFAULT 0, guest INTEGER DEFAULT 0,
 mail INTEGER DEFAULT 0, ocean INTEGER DEFAULT 0, global_ocean INTEGER DEFAULT 0,
 sharing INTEGER DEFAULT 0, PRIMARY KEY(g,uid));
CREATE TABLE IF NOT EXISTS blocks(
 uid INTEGER REFERENCES accounts ON DELETE CASCADE, peer INTEGER REFERENCES accounts ON DELETE CASCADE,
 PRIMARY KEY(uid,peer));
CREATE TABLE IF NOT EXISTS posts(
 id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, g INTEGER NOT NULL,
 uid INTEGER NOT NULL REFERENCES accounts ON DELETE CASCADE, peer INTEGER REFERENCES accounts ON DELETE CASCADE,
 parent INTEGER REFERENCES posts ON DELETE CASCADE, title TEXT NOT NULL, body TEXT NOT NULL,
 tag TEXT DEFAULT '', state TEXT DEFAULT '', due INTEGER DEFAULT 0, created INTEGER NOT NULL,
 media BLOB, filename TEXT);
CREATE INDEX IF NOT EXISTS post_directory ON posts(g,kind,id);
CREATE INDEX IF NOT EXISTS post_owner ON posts(uid,kind,id);
CREATE INDEX IF NOT EXISTS post_target ON posts(peer,kind,state,due);
CREATE INDEX IF NOT EXISTS post_children ON posts(parent);
CREATE TABLE IF NOT EXISTS subscriptions(g INTEGER,uid INTEGER REFERENCES accounts ON DELETE CASCADE,
 peer INTEGER REFERENCES accounts ON DELETE CASCADE, PRIMARY KEY(g,uid,peer));
CREATE TABLE IF NOT EXISTS flags(post INTEGER REFERENCES posts ON DELETE CASCADE,
 uid INTEGER REFERENCES accounts ON DELETE CASCADE, PRIMARY KEY(post,uid));
CREATE TABLE IF NOT EXISTS finds(post INTEGER REFERENCES posts ON DELETE CASCADE,
 uid INTEGER REFERENCES accounts ON DELETE CASCADE, PRIMARY KEY(post,uid));
CREATE TABLE IF NOT EXISTS limits(uid INTEGER REFERENCES accounts ON DELETE CASCADE, action TEXT,
 at INTEGER, PRIMARY KEY(uid,action));
"""


class Denied(ValueError):
    """Expected validation or access failure with user-safe wording."""


def clean(value, limit, optional=False):
    value = unicodedata.normalize("NFC", str(value)).strip()
    value = "".join(
        c for c in value if c == "\n" or unicodedata.category(c) not in {"Cf", "Cc"}
    )
    if len(value) > limit or (not value.strip() and not optional):
        raise Denied("Check the length and required fields.")
    return value


def display(s):
    return discord.utils.escape_markdown(discord.utils.escape_mentions(s))


def moment(raw):
    try:
        result = datetime.strptime(raw, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        stamp = int(result.timestamp())
    except (ValueError, OverflowError, OSError):
        raise Denied("Enter a UTC date as YYYY-MM-DD HH:MM.") from None
    if stamp <= time.time():
        raise Denied("Choose an opening or delivery time in the future.")
    return stamp


class Store:
    def __init__(self, path):
        self.path = path

    def connect(self):
        db = sqlite3.connect(self.path, timeout=8)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def initialize(self):
        db = self.connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError(
                    "Database integrity check failed. Restore a verified backup."
                )
            if db.execute("PRAGMA user_version").fetchone()[0] not in (0, 1):
                raise RuntimeError("Unsupported database version.")
            db.executescript(
                "BEGIN IMMEDIATE;\n" + SCHEMA + "\nPRAGMA user_version=1; COMMIT;"
            )
        finally:
            db.close()

    def transaction(self, fn):
        db = self.connect()
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                return fn(db)
        finally:
            db.close()

    async def run(self, fn):
        return await asyncio.to_thread(self.transaction, fn)


@dataclass(frozen=True)
class Actor:
    uid: int
    g: int
    name: str
    moderator: bool = False


@dataclass(frozen=True)
class Route:
    app: str = "Desktop"
    tab: str = ""
    item: int = 0
    page: int = 0
    query: str = ""


@dataclass
class Result:
    route: Route | None = None
    notice: str = ""
    file: tuple[str, bytes] | None = None
    closed: bool = False


@dataclass
class Input:
    label: str
    limit: int
    default: str = ""
    optional: bool = False
    long: bool = False
    hint: str = ""


@dataclass
class Action:
    label: str
    run: Callable
    fields: tuple = ()


@dataclass
class Screen:
    title: str
    body: str = ""
    color: int | None = None
    art: str = ""
    actions: dict = field(default_factory=dict)
    choices: dict = field(default_factory=dict)
    media: tuple | None = None

    def action(self, key, label, run, *fields):
        self.actions[key] = Action(label, run, fields)

    def link(self, key, label, route):
        self.action(key, label, lambda _: Result(route))

    def choice(self, key, label, route):
        self.choices[str(key)] = (label[:96] or "Untitled", route)


FREE = """NOT EXISTS(SELECT 1 FROM blocks WHERE (uid=:u AND peer=p.uid)
 OR (peer=:u AND uid=p.uid))"""


class Desk:
    """One transaction. Screens and actions use the same authorization predicates."""

    def __init__(self, db, actor, route):
        self.db, self.a, self.r = db, actor, route
        self.u, self.g = actor.uid, actor.g
        self.args = {
            "u": self.u,
            "g": self.g,
            "id": route.item,
            "now": int(time.time()),
        }
        self.account = self.one("SELECT * FROM accounts WHERE uid=:u")
        self.member = self.one("SELECT * FROM members WHERE uid=:u AND g=:g")
        if not self.member:
            raise Denied("Open a new desktop with /os.")

    @staticmethod
    def login(db, a):
        db.execute("INSERT OR IGNORE INTO accounts(uid) VALUES(?)", (a.uid,))
        db.execute(
            """INSERT INTO members(g,uid,name) VALUES(?,?,?) ON CONFLICT(g,uid)
                   DO UPDATE SET name=excluded.name""",
            (a.g, a.uid, clean(a.name, 100)),
        )

    def sql(self, sql, **extra):
        return self.db.execute(sql, self.args | extra)

    def one(self, sql, **extra):
        return self.sql(sql, **extra).fetchone()

    def target(self, uid, flag=None):
        row = self.one(
            f"SELECT * FROM members p WHERE g=:g AND uid=:peer AND {FREE}", peer=uid
        )
        if not row or (flag and not row[flag]):
            raise Denied("That member is unavailable.")
        return row

    def rate(self, key, seconds):
        row = self.one("SELECT at FROM limits WHERE uid=:u AND action=:k", k=key)
        if row and row[0] + seconds > self.args["now"]:
            raise Denied("Please wait a moment before posting again.")
        self.sql("INSERT OR REPLACE INTO limits VALUES(:u,:k,:now)", k=key)

    def insert(self, kind, title, body, **extra):
        if self.one("SELECT count(*) FROM posts WHERE uid=:u")[0] >= 2000:
            raise Denied(
                "Your account holds 2,000 items. Remove an old item before adding another."
            )
        args = {
            "peer": None,
            "parent": None,
            "tag": "",
            "state": "",
            "due": 0,
            "media": None,
            "filename": None,
        } | extra
        return self.sql(
            """INSERT INTO posts(kind,g,uid,peer,parent,title,body,tag,state,due,
            created,media,filename) VALUES(:kind,:g,:u,:peer,:parent,:title,:body,:tag,:state,
            :due,:now,:media,:filename)""",
            kind=kind,
            title=title,
            body=body,
            **args,
        ).lastrowid

    def post(self, kind, where="p.uid=:u"):
        row = self.one(
            f"SELECT * FROM posts p WHERE id=:id AND g=:g AND kind=:k AND ({where})",
            k=kind,
        )
        if row is None:
            raise Denied("This item is private or no longer available.")
        return row

    def rows(self, s, query, make_route, label, **args):
        page = max(0, self.r.page)
        rows = self.sql(
            query + " LIMIT :lim OFFSET :off", lim=PAGE + 1, off=page * PAGE, **args
        ).fetchall()
        for row in rows[:PAGE]:
            dest = make_route(row)
            s.choice(row[0], label(row), dest)
        if not rows:
            s.body += "\n\n*Nothing here yet.*"
        if page:
            s.link("prev", "Previous", replace(self.r, page=page - 1))
        if len(rows) > PAGE:
            s.link("next", "Next", replace(self.r, page=page + 1))

    def directory(self, s, flag, tab):
        self.rows(
            s,
            f"SELECT uid,name FROM members p WHERE g=:g AND uid!=:u AND {flag}=1 AND {FREE} ORDER BY name,uid",
            lambda x: Route(self.r.app, tab, x[0], query=self.r.query),
            lambda x: x["name"],
        )

    def listing(self, s, kind, where, tab="read", **args):
        self.rows(
            s,
            f"SELECT id,title FROM posts p WHERE g=:g AND kind=:kind AND ({where}) ORDER BY id DESC",
            lambda x: Route(self.r.app, tab, x[0]),
            lambda x: x["title"],
            kind=kind,
            **args,
        )

    def article(self, row):
        s = Screen(row["title"], display(row["body"]) + f"\n\n<t:{row['created']}:d>")
        if row["media"]:
            s.media = (row["filename"], row["media"])
        return s

    def erase(self, s, row):
        def remove(v):
            if v[0] != "DELETE":
                raise Denied("Type DELETE to confirm.")
            if row["kind"] == "collection":
                self.sql(
                    "UPDATE posts SET parent=NULL WHERE kind='memory' AND parent=:id"
                )
            self.sql("DELETE FROM posts WHERE id=:id")
            return Result(Route(self.r.app), "Deleted.")

        s.action("delete", "Delete", remove, Input("Type DELETE", 6))

    def render(self):
        return APPS[self.r.app](self)

    def desktop(self):
        s = Screen(
            "Desktop", "Open an application from the switchboard.", art="Desktop"
        )
        if self.account["notices"]:
            count = self.one("""SELECT count(*) FROM posts WHERE kind='letter' AND peer=:u
                AND g=:g AND state='sent' AND due<=:now""")[0]
            s.body += f"\n\nMail tray   ·   **{count}** unarchived"
        return s

    def mailbox(self):
        r = self.r
        s = Screen(
            "Mailbox", "Letters appear in the recipient’s tray at their postmark time."
        )
        if not r.tab:
            for tab, label in (
                ("inbox", "Inbox"),
                ("archive", "Archive"),
                ("draft", "Drafts"),
                ("out", "Outbox"),
                ("people", "Compose"),
            ):
                s.link(tab, label, Route(r.app, tab))
        elif r.tab in ("inbox", "archive", "draft", "out"):
            s.title = r.tab.title()
            where = {
                "inbox": "peer=:u AND state='sent' AND due<=:now",
                "archive": "peer=:u AND state='archive' AND due<=:now",
                "draft": "uid=:u AND state='draft'",
                "out": "uid=:u AND state!='draft'",
            }[r.tab]
            self.listing(s, "letter", where)
        elif r.tab == "people":
            s.body = "Choose a server member who accepts correspondence."
            self.directory(s, "mail", "compose")
        elif r.tab == "compose":
            member = self.target(r.item, "mail")
            s.title = "Envelope for " + member["name"]

            def draft(v):
                paper = v[2].title()
                if paper not in PAPERS:
                    raise Denied("Choose Linen, Blueprint, or Rose.")
                key = self.insert(
                    "letter", v[0], v[1], peer=r.item, tag=paper, state="draft"
                )
                return Result(Route(r.app, "read", key), "Draft saved.")

            s.action(
                "write",
                "Write letter",
                draft,
                Input("Subject", 80, r.query[:80]),
                Input("Letter", 1500, long=True),
                Input("Stationery", 12, "Linen", hint="Linen, Blueprint, Rose"),
            )
        else:
            p = self.post(
                "letter",
                "uid=:u OR (peer=:u AND state IN ('sent','archive') AND due<=:now)",
            )
            s = self.article(p)
            s.art, s.color = p["tag"], PAPERS.get(p["tag"])
            correspondent = p["peer"] if p["uid"] == self.u else p["uid"]
            name = self.one(
                "SELECT name FROM members WHERE uid=:peer AND g=:g", peer=correspondent
            )
            s.body += (
                "\n"
                + ("To " if p["uid"] == self.u else "From ")
                + display(name[0] if name else "former member")
            )
            s.body += (
                "   ·   "
                + p["state"]
                + (f"   ·   <t:{p['due']}:f>" if p["due"] else "")
            )
            if p["uid"] == self.u and p["state"] == "draft":

                def send(v):
                    self.target(p["peer"], "mail")
                    self.rate("postmark", 5)
                    due = moment(v[0]) if v else self.args["now"]
                    self.sql(
                        "UPDATE posts SET state='sent',due=:due WHERE id=:id", due=due
                    )
                    return Result(Route(r.app, "out"), "Envelope postmarked.")

                def edit(v):
                    if v[2].title() not in PAPERS:
                        raise Denied("Choose Linen, Blueprint, or Rose.")
                    self.sql(
                        "UPDATE posts SET title=:t,body=:b,tag=:s WHERE id=:id",
                        t=v[0],
                        b=v[1],
                        s=v[2].title(),
                    )
                    return Result(notice="Draft saved.")

                s.action(
                    "edit",
                    "Edit",
                    edit,
                    Input("Subject", 80, p["title"]),
                    Input("Letter", 1500, p["body"], long=True),
                    Input("Stationery", 12, p["tag"]),
                )
                s.action("send", "Send", send)
                s.action(
                    "schedule",
                    "Schedule",
                    send,
                    Input("UTC delivery · YYYY-MM-DD HH:MM", 16),
                )
                self.erase(s, p)
            elif p["peer"] == self.u:
                if p["state"] == "sent":

                    def archive(_):
                        self.sql("UPDATE posts SET state='archive' WHERE id=:id")
                        return Result(Route(r.app, "archive"), "Filed in archive.")

                    s.action("archive", "Archive", archive)
                try:
                    self.target(p["uid"], "mail")
                except Denied:
                    pass
                else:
                    s.link(
                        "reply",
                        "Reply",
                        Route(r.app, "compose", p["uid"], query="Re: " + p["title"]),
                    )

                def discard(v):
                    if v[0] != "DELETE":
                        raise Denied("Type DELETE to confirm.")
                    self.sql("UPDATE posts SET state='discarded' WHERE id=:id")
                    return Result(Route(r.app), "Removed from your tray.")

                s.action("delete", "Delete", discard, Input("Type DELETE", 6))
            elif p["due"] > self.args["now"]:
                self.erase(s, p)
        return s

    def homepage(self):
        r = self.r
        if r.tab == "directory":
            s = Screen("Homepage directory", "Visit a published page on this server.")
            self.directory(s, "public", "visit")
            return s
        owner = r.item if r.tab in ("visit", "book") else self.u
        p = self.target(owner, "public" if owner != self.u else None)
        if r.tab == "book":
            if not p["guest"]:
                raise Denied("This guestbook is closed.")
            s = Screen("Guestbook", display(p["name"]))
            self.rows(
                s,
                f"""SELECT id,title,body FROM posts p WHERE g=:g AND kind='guest'
                     AND peer=:peer AND {FREE} ORDER BY id DESC""",
                lambda x: Route(r.app, "note", x[0]),
                lambda x: x["title"],
                peer=owner,
            )
            if owner != self.u:

                def sign(v):
                    self.rate("guest", 60)
                    self.insert("guest", self.a.name, v[0], peer=owner)
                    return Result(notice="Signed the guestbook.")

                s.action(
                    "sign", "Sign guestbook", sign, Input("Message", 300, long=True)
                )
            return s
        if r.tab == "note":
            note = self.post("guest", FREE)
            target = self.target(
                note["peer"], "public" if note["peer"] != self.u else None
            )
            if not target["guest"]:
                raise Denied("This guestbook is closed.")
            s = self.article(note)
            if self.u in (note["uid"], note["peer"]):
                self.erase(s, note)
            return s
        s = Screen(
            p["name"] + "'s homepage",
            display(p["bio"]) or "*An unwritten homepage.*",
            THEMES[p["skin"]],
            "Homepage",
        )
        for key in ("status", "interests", "favorites"):
            if p[key]:
                s.body += "\n\n**" + key.title() + "**\n" + display(p[key])
        if owner == self.u:

            def edit(v):
                skin = v[4].title()
                if skin not in THEMES:
                    raise Denied("Choose Phosphor, Amber, or Glacier.")
                self.sql(
                    """UPDATE members SET bio=:bio,interests=:i,status=:s,favorites=:f,skin=:skin
                         WHERE uid=:u AND g=:g""",
                    bio=v[0],
                    i=v[1],
                    s=v[2],
                    f=v[3],
                    skin=skin,
                )
                return Result(notice="Homepage saved.")

            s.action(
                "edit",
                "Edit page",
                edit,
                Input("Biography", 450, p["bio"], True, True),
                Input("Interests", 140, p["interests"], True),
                Input("Status", 100, p["status"], True),
                Input("Favorite things", 160, p["favorites"], True),
                Input("Theme · Phosphor, Amber, Glacier", 12, p["skin"]),
            )
            s.link("dir", "Directory", Route(r.app, "directory"))
            s.link("privacy", "Visibility", Route("Settings", "privacy"))
        if p["guest"]:
            s.link("book", "Guestbook", Route(r.app, "book", owner))
        return s

    def collection(self, key):
        p = self.one(
            f"""SELECT * FROM posts p WHERE id=:c AND kind='collection' AND g=:g AND
              (uid=:u OR ({FREE} AND EXISTS(SELECT 1 FROM posts m WHERE m.parent=p.id
              AND m.kind='invite' AND m.peer=:u AND m.state='accepted')))""",
            c=key,
        )
        if not p:
            raise Denied("This collection is unavailable.")
        return p

    def memories(self):
        r = self.r
        if r.tab == "people":
            collection = self.collection(r.item)
            s = Screen(
                "Invite to collection",
                "Members can preview the collection name before joining.",
            )
            if collection["uid"] != self.u:
                raise Denied("Only the owner can invite.")
            self.rows(
                s,
                f"SELECT uid,name FROM members p WHERE g=:g AND uid!=:u AND sharing=1 AND {FREE} ORDER BY name,uid",
                lambda x: Route(r.app, "invite", r.item, query=str(x[0])),
                lambda x: x["name"],
            )
            return s
        if r.tab == "invite":
            c = self.collection(r.item)
            peer = int(r.query)
            person = self.target(peer, "sharing")
            if c["uid"] != self.u:
                raise Denied("Only the owner can invite.")
            s = Screen("Collection invitation", display(person["name"]))

            def invite(_):
                if self.one(
                    "SELECT 1 FROM posts WHERE parent=:id AND kind='invite' AND peer=:p",
                    p=peer,
                ):
                    raise Denied("An invitation or membership already exists.")
                self.rate("invite", 10)
                self.insert(
                    "invite", c["title"], "", parent=r.item, peer=peer, state="pending"
                )
                return Result(Route(r.app, "collection", r.item), "Invitation filed.")

            s.action("invite", "Invite", invite)
            return s
        if r.tab == "invites":
            s = Screen("Collection invitations")
            self.listing(
                s, "invite", "peer=:u AND state='pending' AND " + FREE, "respond"
            )
            return s
        if r.tab == "respond":
            p = self.post("invite", "peer=:u AND state='pending' AND " + FREE)
            s = Screen(
                p["title"],
                "Joining makes this notebook and its contributions visible to its members.",
            )

            def accept(_):
                if not self.member["sharing"]:
                    raise Denied("Enable collection invites in Settings first.")
                self.sql("UPDATE posts SET state='accepted' WHERE id=:id")
                return Result(
                    Route(r.app, "collection", p["parent"]), "Joined collection."
                )

            s.action("accept", "Join", accept)
            self.erase(s, p)
            return s
        if r.tab == "collections":
            s = Screen(
                "Shared collections", "Create a notebook, then invite its contributors."
            )
            self.listing(
                s,
                "collection",
                "uid=:u OR ("
                + FREE
                + """ AND EXISTS(SELECT 1 FROM posts m WHERE
                         m.parent=p.id AND kind='invite' AND peer=:u AND state='accepted'))""",
                "collection",
            )

            def new(v):
                key = self.insert("collection", v[0], "")
                return Result(Route(r.app, "collection", key))

            s.action("new", "New collection", new, Input("Collection name", 80))
            return s
        if r.tab == "read":
            p = self.post("memory", "uid=:u OR (parent IS NOT NULL AND " + FREE + ")")
            if p["parent"]:
                self.collection(p["parent"])
            s = self.article(p)
            if p["uid"] == self.u:
                self.erase(s, p)
            return s
        parent = None
        s = Screen(
            "Memories",
            "Keep a clipping, a date, or a story. Use /keepsake for a private photograph.",
        )
        if r.tab == "collection":
            c = self.collection(r.item)
            parent = c["id"]
            s.title = c["title"]
            s.body = "Shared with accepted members of this notebook."
            self.listing(s, "memory", "parent=:id AND " + FREE)
            if c["uid"] == self.u:
                s.link("invite", "Invite member", Route(r.app, "people", r.item))
                self.erase(s, c)
            else:

                def leave(_):
                    self.sql(
                        "DELETE FROM posts WHERE parent=:id AND kind='invite' AND peer=:u"
                    )
                    self.sql(
                        "UPDATE posts SET parent=NULL WHERE parent=:id AND uid=:u AND kind='memory'"
                    )
                    return Result(
                        Route(r.app), "Left. Your contributions are now private."
                    )

                s.action("leave", "Leave collection", leave)
        else:
            self.listing(s, "memory", "uid=:u AND parent IS NULL")
            s.link("collections", "Collections", Route(r.app, "collections"))
            s.link("invites", "Invitations", Route(r.app, "invites"))

        def save(v):
            key = self.insert("memory", v[0], v[1], parent=parent)
            return Result(Route(r.app, "read", key), "Memory preserved.")

        s.action(
            "new",
            "Preserve memory",
            save,
            Input("Title or date", 80),
            Input("Story or message", 1500, long=True),
        )
        return s

    def capsule(self):
        if self.r.tab == "read":
            p = self.post("capsule")
            if p["due"] > self.args["now"]:
                return Screen(
                    p["title"], f"Sealed until <t:{p['due']}:F>.", art="Capsule"
                )
            s = self.article(p)
            self.erase(s, p)
            return s
        s = Screen("Time Capsule", "Seal a message for a future version of yourself.")
        self.listing(s, "capsule", "uid=:u")

        def seal(v):
            due = moment(v[2])
            self.insert("capsule", v[0], v[1], due=due)
            return Result(notice="Capsule sealed.")

        s.action(
            "seal",
            "Seal capsule",
            seal,
            Input("Label", 80),
            Input("Contents", 1500, long=True),
            Input("Open in UTC · YYYY-MM-DD HH:MM", 16),
        )
        return s

    def ocean(self):
        r = self.r
        if not self.member["ocean"]:
            s = Screen(
                "Message in a Bottle",
                "Join this server’s ocean to cast and discover anonymous notes.",
            )
            s.link("join", "Ocean preferences", Route("Settings", "privacy"))
            return s
        # Both endpoints must retain their opt-in. A cast's scope is fixed at creation.
        visible = (
            FREE
            + """ AND EXISTS(SELECT 1 FROM members m WHERE m.uid=p.uid AND m.g=p.g AND m.ocean=1
              AND (p.g=:g OR (:world=1 AND p.tag='open sea' AND m.global_ocean=1)))"""
        )
        world = self.member["global_ocean"]
        if r.tab == "shore":
            s = Screen("My shore", "Your casts and any replies you invited.")
            self.listing(s, "bottle", "uid=:u", "bottle")
            return s
        if r.tab == "bottle":
            p = self.one(
                f"""SELECT * FROM posts p WHERE id=:id AND kind='bottle' AND {visible}
                 AND ((uid=:u AND g=:g) OR EXISTS(SELECT 1 FROM finds WHERE post=p.id AND uid=:u))
                 AND NOT EXISTS(SELECT 1 FROM flags WHERE post=p.id AND uid=:u)""",
                world=world,
            )
            if not p:
                raise Denied("This bottle is unavailable.")
            s = self.article(p)
            if p["uid"] == self.u:
                self.erase(s, p)
                self.rows(
                    s,
                    f"""SELECT id,title FROM posts p WHERE parent=:id AND kind='answer' AND {FREE}
                          ORDER BY id DESC""",
                    lambda x: Route(r.app, "answer", x[0]),
                    lambda x: x["title"],
                )
            else:
                if p["state"] == "replies" and not self.one(
                    "SELECT 1 FROM posts WHERE parent=:id AND uid=:u AND kind='answer'"
                ):

                    def reply(v):
                        self.rate("answer", 60)
                        self.insert(
                            "answer",
                            "Reply from the ocean",
                            v[0],
                            parent=p["id"],
                            peer=p["uid"],
                        )
                        return Result(notice="Reply tucked into the bottle.")

                    s.action(
                        "reply",
                        "Reply anonymously",
                        reply,
                        Input("Reply", 400, long=True),
                    )
                self.safety(s, p)
            return s
        if r.tab == "answer":
            p = self.one(f"""SELECT p.* FROM posts p JOIN posts b ON b.id=p.parent
                   WHERE p.id=:id AND p.kind='answer' AND b.uid=:u AND b.g=:g AND {FREE}
                   AND NOT EXISTS(SELECT 1 FROM flags WHERE post=p.id AND uid=:u)""")
            if not p:
                raise Denied("Reply unavailable.")
            s = self.article(p)
            self.safety(s, p)
            return s
        s = Screen(
            "Message in a Bottle",
            "Cast a note, or walk the shore for an unread bottle.",
        )

        def cast(v):
            permission = v[1].lower()
            if permission not in ("yes", "no"):
                raise Denied("Enter yes or no for replies.")
            self.rate("cast", 300)
            key = self.insert(
                "bottle",
                "Unmarked bottle",
                v[0],
                tag="open sea" if world else "local",
                state="replies" if permission == "yes" else "sealed",
            )
            return Result(Route(r.app, "bottle", key), "Bottle released.")

        def find(_):
            self.rate("find", 5)
            p = self.one(
                f"""SELECT id FROM posts p WHERE kind='bottle' AND uid!=:u AND {visible}
              AND NOT EXISTS(SELECT 1 FROM finds WHERE post=p.id AND uid=:u)
              AND NOT EXISTS(SELECT 1 FROM flags WHERE post=p.id) ORDER BY RANDOM() LIMIT 1""",
                world=world,
            )
            if not p:
                return Result(notice="The tide is quiet. Try again later.")
            self.sql("INSERT INTO finds VALUES(:p,:u)", p=p[0])
            return Result(Route(r.app, "bottle", p[0]))

        s.action(
            "cast",
            "Cast bottle",
            cast,
            Input("Anonymous message", 500, long=True),
            Input("Invite one reply per finder? yes / no", 3, "no"),
        )
        s.action("find", "Discover", find)
        s.link("mine", "My shore", Route(r.app, "shore"))
        return s

    def safety(self, s, p):
        def report(_):
            self.sql("INSERT OR IGNORE INTO flags VALUES(:id,:u)")
            return Result(
                Route(self.r.app), "Reported to the author’s server moderators."
            )

        def block(_):
            self.block(p["uid"])
            return Result(Route(self.r.app), "Author blocked.")

        s.action("report", "Report", report)
        s.action("block", "Block author", block)

    def block(self, uid):
        if uid == self.u:
            raise Denied("Choose another member.")
        self.sql("INSERT OR IGNORE INTO blocks VALUES(:u,:p)", p=uid)
        self.sql(
            """UPDATE posts SET state='draft',due=0 WHERE kind='letter' AND state='sent'
              AND due>:now AND ((uid=:u AND peer=:p) OR (uid=:p AND peer=:u))""",
            p=uid,
        )
        self.sql(
            """DELETE FROM subscriptions WHERE (uid=:u AND peer=:p) OR (uid=:p AND peer=:u)""",
            p=uid,
        )

    def encyclopedia(self):
        r = self.r
        if r.tab == "read":
            p = self.post("entry", FREE)
            s = self.article(p)
            s.body = "**" + display(p["tag"]) + "**\n" + s.body
            if self.a.moderator:

                def update(v):
                    self.sql(
                        "UPDATE posts SET title=:t,tag=:c,body=:b WHERE id=:id",
                        t=v[0],
                        c=v[1],
                        b=v[2],
                    )
                    return Result(notice="Entry updated.")

                s.action(
                    "edit",
                    "Edit entry",
                    update,
                    Input("Title", 80, p["title"]),
                    Input("Category", 40, p["tag"]),
                    Input("Entry", 1500, p["body"], long=True),
                )
                self.erase(s, p)
            return s
        s = Screen(
            "Community Database",
            "Browse the server index or search by title, category, and text.",
        )
        self.listing(
            s,
            "entry",
            FREE + " AND instr(lower(title||' '||tag||' '||body),lower(:q))>0",
            q=r.query,
        )
        s.action(
            "search",
            "Search",
            lambda v: Result(Route(r.app, query=v[0])),
            Input("Search · blank shows all", 80, r.query, True),
        )
        if self.a.moderator:

            def create(v):
                key = self.insert("entry", v[0], v[2], tag=v[1])
                return Result(Route(r.app, "read", key))

            s.action(
                "new",
                "Create entry",
                create,
                Input("Title", 80),
                Input("Category", 40),
                Input("Entry", 1500, long=True),
            )
        return s

    def radio(self):
        r = self.r
        if r.tab == "read":
            p = self.post("broadcast", FREE)
            s = self.article(p)
            if p["uid"] == self.u:
                self.erase(s, p)
            else:
                s.link("station", "Visit station", Route(r.app, "station", p["uid"]))
            return s
        if r.tab == "stations":
            s = Screen("Station dial", "Stations with broadcasts in this server.")
            self.rows(
                s,
                f"""SELECT uid,name FROM members p WHERE g=:g AND {FREE} AND EXISTS(
                  SELECT 1 FROM posts b WHERE b.g=:g AND b.uid=p.uid AND kind='broadcast') ORDER BY name,uid""",
                lambda x: Route(r.app, "station", x[0]),
                lambda x: x["name"],
            )
            return s
        if r.tab == "station":
            person = self.target(r.item)
            s = Screen(person["name"] + " FM", "Station archive")
            self.listing(s, "broadcast", "uid=:id")
            if r.item != self.u:
                sub = self.one(
                    "SELECT 1 FROM subscriptions WHERE g=:g AND uid=:u AND peer=:id"
                )

                def toggle(_):
                    if sub:
                        self.sql(
                            "DELETE FROM subscriptions WHERE g=:g AND uid=:u AND peer=:id"
                        )
                    else:
                        self.sql("INSERT INTO subscriptions VALUES(:g,:u,:id)")
                    return Result(notice="Station preferences saved.")

                s.action("subscribe", "Unsubscribe" if sub else "Subscribe", toggle)
            return s
        s = Screen(
            "Radio",
            "Your subscriptions play here. Use /airwave to attach an audio broadcast.",
        )
        self.listing(
            s,
            "broadcast",
            FREE + " AND uid IN (SELECT peer FROM subscriptions WHERE uid=:u AND g=:g)",
        )
        s.link("dial", "Station dial", Route(r.app, "stations"))
        s.link("archive", "My station", Route(r.app, "station", self.u))

        def publish(v):
            self.rate("radio", 30)
            key = self.insert("broadcast", v[0], v[1])
            return Result(Route(r.app, "read", key), "On the air.")

        s.action(
            "publish",
            "Broadcast",
            publish,
            Input("Headline", 80),
            Input("Transmission", 800, long=True),
        )
        return s

    def settings(self):
        r = self.r
        if r.tab == "privacy":
            s = Screen(
                "Application permissions",
                "Preferences apply to this server. Global discovery requires both servers’ participants to opt in.",
            )
            for col, label in (
                ("public", "Publish homepage"),
                ("guest", "Guestbook"),
                ("mail", "Accept letters"),
                ("sharing", "Collection invitations"),
                ("ocean", "Join ocean"),
                ("global_ocean", "Cross-server ocean"),
            ):
                on = bool(self.member[col])

                def toggle(_, col=col, on=on):
                    self.sql(
                        f"UPDATE members SET {col}=:v WHERE uid=:u AND g=:g",
                        v=int(not on),
                    )
                    if col == "mail" and on:
                        self.sql("""UPDATE posts SET state='draft',due=0 WHERE kind='letter'
                                 AND peer=:u AND g=:g AND state='sent' AND due>:now""")
                    if col == "sharing" and on:
                        self.sql(
                            "DELETE FROM posts WHERE kind='invite' AND g=:g AND peer=:u AND state='pending'"
                        )
                    return Result(notice="Permission saved.")

                s.action(col, ("On · " if on else "Off · ") + label, toggle)
            return s
        if r.tab == "blocked":
            s = Screen(
                "Blocked users",
                "Anonymous correspondents keep their identity. Select an entry to unblock.",
            )
            self.rows(
                s,
                "SELECT rowid FROM blocks WHERE uid=:u ORDER BY rowid DESC",
                lambda x: Route(r.app, "unblock", x[0]),
                lambda x: f"Block record {x[0]}",
            )

            def block(v):
                if not v[0].isascii() or not v[0].isdigit() or int(v[0]) >= 2**63:
                    raise Denied("Enter a valid member ID.")
                uid = int(v[0])
                self.target(uid)
                self.block(uid)
                return Result(notice="Member blocked.")

            s.action(
                "block", "Block by member ID", block, Input("Discord member ID", 19)
            )
            return s
        if r.tab == "unblock":
            if not self.one("SELECT 1 FROM blocks WHERE rowid=:id AND uid=:u"):
                raise Denied("Block unavailable.")
            s = Screen("Block record " + str(r.item))

            def unblock(_):
                self.sql("DELETE FROM blocks WHERE rowid=:id AND uid=:u")
                return Result(Route(r.app, "blocked"), "Block removed.")

            s.action("unblock", "Unblock", unblock)
            return s
        if r.tab in ("reports", "review"):
            if not self.a.moderator:
                raise Denied("Manage Server permission required.")
            if r.tab == "reports":
                s = Screen(
                    "Ocean reports", "Reported casts and replies from this server."
                )
                self.rows(
                    s,
                    """SELECT id,title FROM posts WHERE g=:g AND EXISTS(
                     SELECT 1 FROM flags WHERE post=posts.id) ORDER BY id""",
                    lambda x: Route(r.app, "review", x[0]),
                    lambda x: x["title"],
                )
                return s
            p = self.one("""SELECT * FROM posts WHERE id=:id AND g=:g AND EXISTS(
                 SELECT 1 FROM flags WHERE post=:id)""")
            if not p:
                raise Denied("Report unavailable.")
            s = self.article(p)
            self.erase(s, p)

            def dismiss(_):
                self.sql("DELETE FROM flags WHERE post=:id")
                return Result(Route(r.app, "reports"), "Report dismissed.")

            s.action("dismiss", "Dismiss", dismiss)
            return s
        s = Screen(
            "Settings",
            "Account settings travel with you. Application permissions belong to this server.",
        )
        s.link("profile", "Profile", Route("Homepage"))
        s.link("privacy", "App permissions", Route(r.app, "privacy"))
        s.link("blocks", "Blocked users", Route(r.app, "blocked"))

        def theme(_):
            names = list(THEMES)
            name = names[(names.index(self.account["theme"]) + 1) % len(names)]
            self.sql("UPDATE accounts SET theme=:t WHERE uid=:u", t=name)
            return Result(notice="Theme saved.")

        def notify(_):
            self.sql("UPDATE accounts SET notices=1-notices WHERE uid=:u")
            return Result(notice="Desktop mail indicator updated.")

        s.action("theme", "Theme · " + self.account["theme"], theme)
        s.action(
            "notice",
            "Mail indicator · " + ("on" if self.account["notices"] else "off"),
            notify,
        )
        s.action("export", "Export data", self.export)

        def forget(v):
            if v[0] != "DELETE MY ACCOUNT":
                raise Denied("Enter DELETE MY ACCOUNT to erase your data.")
            self.sql("""UPDATE posts SET parent=NULL WHERE kind='memory' AND parent IN
                     (SELECT id FROM posts WHERE kind='collection' AND uid=:u)""")
            self.sql("DELETE FROM accounts WHERE uid=:u")
            return Result(notice="Account and associated data erased.", closed=True)

        s.action(
            "forget",
            "Erase account",
            forget,
            Input("All servers · type DELETE MY ACCOUNT", 17),
        )
        if self.a.moderator:
            s.link("reports", "Ocean reports", Route(r.app, "reports"))
        return s

    def export(self, _):
        import zipfile

        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            data = {
                "account": dict(self.account),
                "server_profiles": [
                    dict(x) for x in self.sql("SELECT * FROM members WHERE uid=:u")
                ],
                "stations": [
                    dict(x)
                    for x in self.sql("SELECT g,peer FROM subscriptions WHERE uid=:u")
                ],
                "posts": [],
            }
            for row in self.sql("""SELECT * FROM posts WHERE uid=:u OR (peer=:u AND kind='letter'
                        AND state IN ('sent','archive') AND due<=:now) ORDER BY id"""):
                post = dict(row)
                media = post.pop("media")
                if post["kind"] == "capsule" and post["due"] > self.args["now"]:
                    post.pop("body")
                if post["kind"] == "answer":
                    post.pop("peer")
                    post.pop("parent")
                if media:
                    archive.writestr(str(post["id"]) + "-" + post["filename"], media)
                data["posts"].append(post)
            archive.writestr(
                "account.json", json.dumps(data, ensure_ascii=False, indent=2)
            )
        if stream.tell() > 9_500_000:
            raise Denied(
                "Export exceeds Discord’s file limit. Save attachments individually and remove them before retrying."
            )
        return Result(
            file=("cord-os.zip", stream.getvalue()), notice="Account export attached."
        )


APPS = {
    "Desktop": Desk.desktop,
    "Mailbox": Desk.mailbox,
    "Homepage": Desk.homepage,
    "Memories": Desk.memories,
    "Time Capsule": Desk.capsule,
    "Bottle": Desk.ocean,
    "Community Database": Desk.encyclopedia,
    "Radio": Desk.radio,
    "Settings": Desk.settings,
}


@lru_cache(maxsize=32)
def insignia(app, color):
    """Small pixel-art terminal, envelope or capsule. All text stays native."""
    im = Image.new("RGB", (48, 48), "#172125")
    d = ImageDraw.Draw(im)
    ink = f"#{color:06x}"
    d.rectangle((2, 2, 45, 45), outline=ink)
    if app in PAPERS:
        d.rectangle((8, 15, 39, 33), outline=ink, width=2)
        d.line([(9, 16), (24, 26), (38, 16)], fill=ink, width=2)
        d.rectangle((30, 18, 34, 22), fill=ink)
    elif app == "Capsule":
        d.rounded_rectangle((15, 8, 32, 39), radius=8, outline=ink, width=2)
        d.rectangle((15, 22, 32, 25), fill=ink)
    else:
        d.rectangle((8, 10, 39, 32), outline=ink, width=2)
        d.line([(13, 17), (17, 20), (13, 23)], fill=ink, width=2)
        d.line((21, 23, 26, 23), fill=ink, width=2)
        d.rectangle((20, 33, 27, 36), fill=ink)
        d.line((14, 37, 33, 37), fill=ink, width=2)
    out = io.BytesIO()
    im.resize((144, 144), Image.Resampling.NEAREST).save(out, "PNG")
    return out.getvalue()


@dataclass
class Session:
    actor: Actor
    history: list = field(default_factory=lambda: [Route()])
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    revision: int = 0
    expires: float = field(default_factory=lambda: time.monotonic() + 720)
    view: discord.ui.View | None = None
    message_id: int | None = None
    timer: asyncio.TimerHandle | None = None
    origin: discord.Interaction | None = None

    @property
    def route(self):
        return self.history[-1]

    def go(self, route):
        if route != self.route:
            self.history.append(route)
            self.history = self.history[-32:]


def actor(i):
    if not i.guild_id or not isinstance(i.user, discord.Member):
        raise Denied("Open CORD OS inside a server.")
    return Actor(i.user.id, i.guild_id, i.user.display_name, i.permissions.manage_guild)


async def private(i, message):
    try:
        if i.response.is_done():
            await i.followup.send(
                message, ephemeral=True, allowed_mentions=discord.AllowedMentions.none()
            )
        else:
            await i.response.send_message(message, ephemeral=True)
    except discord.HTTPException:
        LOG.info("interaction_notice_expired")


class Form(discord.ui.Modal):
    def __init__(self, view, key, action):
        super().__init__(title=action.label[:45], timeout=300)
        self.panel, self.key = view, key
        self.fields = []
        for spec in action.fields:
            box = discord.ui.TextInput(
                default=spec.default or None,
                placeholder=spec.hint or None,
                required=not spec.optional,
                max_length=spec.limit,
                style=discord.TextStyle.paragraph
                if spec.long
                else discord.TextStyle.short,
            )
            self.fields.append(box)
            self.add_item(discord.ui.Label(text=spec.label, component=box))

    async def on_submit(self, i):
        await self.panel.dispatch(
            i, "action", self.key, [box.value for box in self.fields]
        )

    async def on_error(self, i, error):
        await self.panel.client.failure(i, error)


class Panel(discord.ui.View):
    def __init__(self, client, session, screen):
        super().__init__(timeout=720)
        self.client, self.session, self.version = client, session, session.revision
        self.route = session.route
        self.menu(
            "Switch application", [(a, a) for a in APPS if a != "Desktop"], "app", 0
        )
        if screen.choices:
            self.menu(
                "Open an item",
                [(label, k) for k, (label, _) in screen.choices.items()],
                "choice",
                1,
            )
        for index, (key, action) in enumerate(screen.actions.items()):
            self.button(action.label, "action", key, 2 + index // 5, action)
        for label in ("Home", "Back", "Refresh", "Close"):
            self.button(label, "nav", label, 4)

    def menu(self, label, options, kind, row):
        select = discord.ui.Select(
            placeholder=label,
            row=row,
            options=[
                discord.SelectOption(label=name, value=key) for name, key in options
            ],
        )

        async def callback(i):
            await self.dispatch(i, kind, select.values[0])

        select.callback = callback
        self.add_item(select)

    def button(self, label, kind, key, row, action=None):
        button = discord.ui.Button(
            label=label,
            row=row,
            style=discord.ButtonStyle.secondary,
            disabled=(
                kind == "nav"
                and (
                    (key == "Back" and len(self.session.history) == 1)
                    or (key == "Home" and self.route == Route())
                )
            ),
        )

        async def callback(i):
            if action and action.fields:
                try:
                    self.guard(i)
                    await i.response.send_modal(Form(self, key, action))
                except Denied as e:
                    await private(i, str(e))
            else:
                await self.dispatch(i, kind, key)

        button.callback = callback
        self.add_item(button)

    def guard(self, i):
        a = actor(i)
        s = self.session
        if (a.uid, a.g) != (s.actor.uid, s.actor.g):
            raise Denied("This desktop belongs to another member.")
        if (
            self.client.sessions.get((a.uid, a.g)) is not s
            or s.revision != self.version
            or self.route != s.route
            or time.monotonic() >= s.expires
            or not i.message
            or i.message.id != s.message_id
        ):
            raise Denied(
                "That screen has expired. Use the current desktop or open /os."
            )
        return a

    async def dispatch(self, i, kind, key, values=None):
        s = self.session
        try:
            self.guard(i)
            await i.response.defer()
            async with s.lock:
                a = self.guard(i)
                result = Result()
                if kind == "nav":
                    if key == "Close":
                        result.closed = True
                        result.notice = "Desktop closed."
                    elif key == "Home":
                        s.history = [Route()]
                    elif key == "Back" and len(s.history) > 1:
                        s.history.pop()
                elif kind == "app" and key in APPS:
                    s.go(Route(key))
                else:

                    def execute(db):
                        screen = Desk(db, a, s.route).render()
                        if kind == "choice" and key in screen.choices:
                            return Result(screen.choices[key][1])
                        action = screen.actions.get(key) if kind == "action" else None
                        if not action or len(action.fields) != len(values or []):
                            raise Denied(
                                "This control is no longer available. Refresh the desktop."
                            )
                        return action.run(
                            [
                                clean(v, spec.limit, spec.optional)
                                for v, spec in zip(values or [], action.fields)
                            ]
                        )

                    result = await self.client.store.run(execute)
                if result.closed:
                    self.client.expire(s)
                    await i.edit_original_response(
                        content=result.notice, embed=None, view=None, attachments=[]
                    )
                    return
                if result.route:
                    s.go(result.route)
                await self.client.paint(i, s, a, result.notice)
                if result.file:
                    name, blob = result.file
                    await i.followup.send(
                        file=discord.File(io.BytesIO(blob), filename=name),
                        ephemeral=True,
                    )
        except Denied as e:
            await private(i, str(e))
        except (discord.HTTPException, sqlite3.Error, OSError) as e:
            await self.client.failure(i, e)

    async def on_error(self, i, error, item):
        await self.client.failure(i, error)


class Cord(discord.Client):
    def __init__(self, store):
        intents = discord.Intents.none()
        intents.guilds = True
        super().__init__(
            intents=intents,
            allowed_mentions=discord.AllowedMentions.none(),
            max_messages=None,
        )
        self.tree = app_commands.CommandTree(self)
        self.store = store
        self.sessions = {}

    def expire(self, s):
        key = (s.actor.uid, s.actor.g)
        if self.sessions.get(key) is s:
            del self.sessions[key]
        if s.view:
            s.view.stop()
        if s.timer:
            s.timer.cancel()

    async def retire(self, s):
        async with s.lock:
            self.expire(s)
            if s.origin and not s.origin.is_expired():
                try:
                    await s.origin.edit_original_response(
                        content="Desktop session ended. Open /os to reconnect.",
                        embed=None,
                        attachments=[],
                        view=None,
                    )
                except discord.HTTPException:
                    LOG.info("session_message_unavailable")

    async def paint(self, i, s, a, notice=""):
        def build(db):
            desk = Desk(db, a, s.route)
            try:
                screen = desk.render()
            except Denied as e:
                screen = Screen("Item unavailable", str(e))
            return screen, desk.account["theme"]

        screen, theme = await self.store.run(build)
        color = screen.color or THEMES[theme]
        embed = discord.Embed(
            title=display(screen.title)[:256],
            description=screen.body[:4096] or None,
            color=color,
        )
        embed.set_author(name="CORD OS  /  " + s.route.app.upper())
        embed.set_footer(text=notice or "PRIVATE DESKTOP   ·   12 MIN SESSION")
        files = []
        if screen.art:
            files.append(
                discord.File(
                    io.BytesIO(insignia(screen.art, color)), filename="panel.png"
                )
            )
            embed.set_thumbnail(url="attachment://panel.png")
        if screen.media:
            name, media = screen.media
            files.append(discord.File(io.BytesIO(media), filename=name))
            if name.endswith(".jpg"):
                embed.set_image(url="attachment://" + name)
        old = s.view
        s.revision += 1
        view = Panel(self, s, screen)
        try:
            message = await i.edit_original_response(
                content=None, embed=embed, view=view, attachments=files
            )
        except BaseException:
            s.revision -= 1
            view.stop()
            raise
        if old:
            old.stop()
        s.message_id, s.view = message.id, view

    async def open(self, i):
        a = actor(i)
        await i.response.defer(ephemeral=True, thinking=True)
        await self.store.run(lambda db: Desk.login(db, a))
        key = (a.uid, a.g)
        while key in self.sessions:
            await self.retire(self.sessions[key])
        s = Session(a, origin=i)
        self.sessions[key] = s
        s.timer = asyncio.get_running_loop().call_later(
            720, lambda: asyncio.create_task(self.retire(s))
        )
        async with s.lock:
            await self.paint(i, s, a)

    async def failure(self, i, e):
        if isinstance(e, Denied):
            return await private(i, str(e))
        LOG.error("interaction_failure type=%s interaction=%s", type(e).__name__, i.id)
        await private(
            i,
            "The operation could not be displayed. Refresh or reopen /os to check its status.",
        )

    async def setup_hook(self):
        await asyncio.to_thread(self.store.initialize)
        if test_guild := os.getenv("CORD_GUILD_ID"):
            guild = discord.Object(id=int(test_guild))
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
        else:
            await self.tree.sync()

    async def close(self):
        for s in list(self.sessions.values()):
            self.expire(s)
        await super().close()


def prepare_media(raw, photo):
    if photo:
        try:
            with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
                if im.width * im.height > 12_000_000:
                    raise Denied("Choose a photograph under 12 megapixels.")
                im.thumbnail((1280, 1280))
                out = io.BytesIO()
                im.convert("RGB").save(out, "JPEG", quality=82)
                return "keepsake.jpg", out.getvalue()
        except (ValueError, OSError, Image.DecompressionBombError) as e:
            raise Denied(
                "Choose a valid JPEG, PNG, or WebP under 12 megapixels."
            ) from e
    if raw.startswith(b"OggS") and b"OpusHead" in raw[:256]:
        return "transmission.ogg", raw
    raise Denied("Choose an Ogg Opus recording.")


def make_client(path):
    client = Cord(Store(path))

    @client.tree.command(name="os", description="Open your private CORD OS desktop.")
    @app_commands.guild_only()
    async def desktop(i: discord.Interaction):
        await client.open(i)

    async def upload(i, title, attachment, photo):
        a = actor(i)
        title = clean(title, 80)
        if attachment.size > 2_000_000:
            raise Denied("Choose a file under 2 MB.")
        await i.response.defer(ephemeral=True, thinking=True)
        raw = await attachment.read()
        if not raw or len(raw) > 2_000_000:
            raise Denied("Choose a nonempty file under 2 MB.")
        filename, blob = await asyncio.to_thread(prepare_media, raw, photo)

        def save(db):
            Desk.login(db, a)
            desk = Desk(db, a, Route())
            desk.rate("upload" if photo else "radio", 30)
            used = desk.one(
                "SELECT coalesce(sum(length(media)),0) FROM posts WHERE uid=:u"
            )[0]
            if used + len(blob) > 6_000_000:
                raise Denied("Your 6 MB attachment storage is full.")
            desk.insert(
                "memory" if photo else "broadcast",
                title,
                "Photograph" if photo else "Audio broadcast",
                media=blob,
                filename=filename,
            )

        await client.store.run(save)
        await i.edit_original_response(
            content="Photograph preserved in Memories."
            if photo
            else "Audio published to your station."
        )

    @client.tree.command(
        name="keepsake", description="Preserve a private photograph in Memories (2 MB)."
    )
    @app_commands.guild_only()
    async def keepsake(i: discord.Interaction, title: str, photo: discord.Attachment):
        await upload(i, title, photo, True)

    @client.tree.command(
        name="airwave",
        description="Publish an Ogg Opus audio recording to your server station (2 MB).",
    )
    @app_commands.guild_only()
    async def airwave(i: discord.Interaction, title: str, audio: discord.Attachment):
        await upload(i, title, audio, False)

    @client.tree.error
    async def error(i, e):
        await client.failure(i, getattr(e, "original", e))

    return client


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    token = os.environ.get("DISCORD_TOKEN")
    if not token:
        raise SystemExit("Set DISCORD_TOKEN to your Discord application bot token.")
    os.umask(0o077)
    path = Path(os.getenv("CORD_DB", "cord-data/cord.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    make_client(str(path)).run(token, log_handler=None)


if __name__ == "__main__":
    main()
