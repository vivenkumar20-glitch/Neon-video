import asyncio
import io
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord
from PIL import Image

from main import (
    Actor,
    Cord,
    Denied,
    Desk,
    Form,
    Route,
    Session,
    Store,
    clean,
    moment,
    prepare_media,
)


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = str(Path(self.temp.name) / "desktop.sqlite")
        self.db = Store(self.path)
        self.db.initialize()
        self.al = Actor(101, 9, "Aline")
        self.be = Actor(102, 9, "Bea")
        self.cy = Actor(103, 9, "Cy")
        for user in (self.al, self.be, self.cy):
            self.db.transaction(lambda conn, user=user: Desk.login(conn, user))

    def screen(self, user, route, action=None, values=()):
        def work(conn):
            screen = Desk(conn, user, route).render()
            return screen if action is None else screen.actions[action].run(values)

        return self.db.transaction(work)

    def toggle(self, user, key):
        return self.screen(user, Route("Settings", "privacy"), key)

    def letter(self):
        self.toggle(self.be, "mail")
        return self.screen(
            self.al,
            Route("Mailbox", "compose", self.be.uid),
            "write",
            ("Old photographs", "Remember the summer?", "Linen"),
        ).route

    def test_postmark_and_restart(self):
        draft = self.letter()
        self.screen(self.al, draft, "schedule", ("2099-08-04 14:00",))
        self.assertNotIn("send", self.screen(self.al, draft).actions)
        with self.assertRaises(Denied):
            self.screen(self.be, draft)
        self.db = Store(self.path)
        self.db.initialize()
        with patch("main.time.time", return_value=4102444800):
            inbox = self.screen(self.be, Route("Mailbox", "inbox"))
            self.assertEqual(len(inbox.choices), 1)
            self.assertIn("Remember", self.screen(self.be, draft).body)
            self.screen(self.be, draft, "archive")
            self.assertFalse(self.screen(self.be, Route("Mailbox", "inbox")).choices)
            self.assertEqual(
                len(self.screen(self.be, Route("Mailbox", "archive")).choices), 1
            )
        with self.assertRaises(Denied):
            self.screen(self.cy, draft)

    def test_revoke_before_delivery(self):
        draft = self.letter()
        self.screen(self.al, draft, "schedule", ("2099-08-04 14:00",))
        self.toggle(self.be, "mail")
        self.assertIn("send", self.screen(self.al, draft).actions)
        with self.assertRaises(Denied):
            self.screen(self.al, draft, "send")

    def test_capsule_sealed_even_in_export(self):
        self.screen(
            self.al,
            Route("Time Capsule"),
            "seal",
            ("Birthday", "secret letter", "2099-08-04 14:00"),
        )
        dest = next(iter(self.screen(self.al, Route("Time Capsule")).choices.values()))[
            1
        ]
        self.assertNotIn("secret letter", self.screen(self.al, dest).body)
        result = self.screen(self.al, Route("Settings"), "export")
        with zipfile.ZipFile(io.BytesIO(result.file[1])) as archive:
            self.assertNotIn(
                "body", json.loads(archive.read("account.json"))["posts"][0]
            )
        with patch("main.time.time", return_value=4102444800):
            self.assertIn("secret letter", self.screen(self.al, dest).body)

    def test_collection_requires_acceptance(self):
        self.toggle(self.be, "sharing")
        col = self.screen(
            self.al, Route("Memories", "collections"), "new", ("Field notes",)
        ).route
        self.screen(
            self.al,
            Route("Memories", "invite", col.item, query=str(self.be.uid)),
            "invite",
        )
        with self.assertRaises(Denied):
            self.screen(self.be, col)
        invitation = next(
            iter(self.screen(self.be, Route("Memories", "invites")).choices.values())
        )[1]
        self.screen(self.be, invitation, "accept")
        memory = self.screen(self.be, col, "new", ("Day 1", "the lake")).route
        self.assertIn("the lake", self.screen(self.al, memory).body)
        with self.assertRaises(Denied):
            self.screen(self.cy, memory)
        self.screen(self.be, col, "leave")
        with self.assertRaises(Denied):
            self.screen(self.al, memory)

    def test_ocean_opt_in_reply_report_and_block(self):
        for user in (self.al, self.be, self.cy):
            self.toggle(user, "ocean")
        route = Route("Bottle")
        post = self.screen(self.al, route, "cast", ("A quiet day", "yes")).route
        with self.assertRaises(Denied):
            self.screen(self.cy, post)
        found = self.screen(self.be, route, "find").route
        self.screen(self.be, found, "reply", ("Hello from the shore",))
        self.assertNotIn("reply", self.screen(self.be, found).actions)
        reply = next(iter(self.screen(self.al, post).choices.values()))[1]
        self.assertIn("Hello", self.screen(self.al, reply).body)
        self.screen(self.al, reply, "report")
        mod = Actor(103, 9, "Cy", True)
        self.assertTrue(self.screen(mod, Route("Settings", "reports")).choices)
        with self.assertRaises(Denied):
            self.screen(self.cy, Route("Settings", "reports"))
        self.screen(self.be, found, "block")
        with self.assertRaises(Denied):
            self.screen(self.be, found)

    def test_cross_server_default_and_revocation(self):
        far = Actor(204, 10, "Far")
        self.db.transaction(lambda c: Desk.login(c, far))
        for user in (self.al, far):
            self.toggle(user, "ocean")
        self.toggle(self.al, "global_ocean")
        cast = self.screen(self.al, Route("Bottle"), "cast", ("Far shore", "no")).route
        self.assertIsNone(self.screen(far, Route("Bottle"), "find").route)
        self.toggle(far, "global_ocean")
        with patch("main.time.time", return_value=time.time() + 6):
            self.assertEqual(self.screen(far, Route("Bottle"), "find").route, cast)
        self.toggle(self.al, "global_ocean")
        with self.assertRaises(Denied):
            self.screen(far, cast)

    def test_homepage_directory_and_radio(self):
        home = Route("Homepage", "visit", self.al.uid)
        with self.assertRaises(Denied):
            self.screen(self.be, home)
        self.toggle(self.al, "public")
        self.toggle(self.al, "guest")
        self.screen(
            self.be, Route("Homepage", "book", self.al.uid), "sign", ("Wonderful page",)
        )
        self.assertTrue(
            self.screen(self.al, Route("Homepage", "book", self.al.uid)).choices
        )
        post = self.screen(
            self.al, Route("Radio"), "publish", ("Night shift", "Cloudless sky")
        ).route
        self.screen(self.be, Route("Radio", "station", self.al.uid), "subscribe")
        self.assertIn(str(post.item), self.screen(self.be, Route("Radio")).choices)
        self.screen(self.be, Route("Settings", "blocked"), "block", (str(self.al.uid),))
        self.assertFalse(self.screen(self.be, Route("Radio")).choices)
        with self.assertRaises(Denied):
            self.screen(self.be, home)

    async def test_transactions_and_permission_changes(self):
        def save(db):
            Desk(db, self.al, Route()).insert("memory", "Snapshot", "One line")

        await asyncio.gather(*(self.db.run(save) for _ in range(18)))
        self.assertEqual(len(self.screen(self.al, Route("Memories")).choices), 10)
        self.assertEqual(
            len(self.screen(self.al, Route("Memories", page=1)).choices), 8
        )
        mod = Actor(101, 9, "Aline", True)
        route = self.screen(
            mod, Route("Community Database"), "new", ("Birds", "Guide", "Swifts")
        ).route
        self.assertNotIn("edit", self.screen(self.al, route).actions)
        self.assertEqual(
            len(
                self.screen(self.be, Route("Community Database", query="guide")).choices
            ),
            1,
        )
        with self.assertRaises(Denied):
            self.screen(self.al, Route("Settings"), "forget", ("oops",))
        self.screen(self.al, Route("Settings"), "forget", ("DELETE MY ACCOUNT",))
        with self.assertRaises(Denied):
            self.screen(self.al, Route())

    async def test_real_component_navigation_and_expiration(self):
        client = Cord(self.db)

        def session(a):
            s = Session(a)
            client.sessions[(a.uid, a.g)] = s
            return s

        s = session(self.al)
        other = session(self.be)
        i = SimpleNamespace(
            message=SimpleNamespace(id=11),
            response=AsyncMock(),
            edit_original_response=AsyncMock(return_value=SimpleNamespace(id=11)),
        )
        with patch("main.actor", return_value=self.al):
            await client.paint(i, s, self.al)
            old = s.view
            await old.dispatch(i, "app", "Mailbox")
            self.assertEqual(s.route, Route("Mailbox"))
            with self.assertRaises(Denied):
                old.guard(i)
            await s.view.dispatch(i, "nav", "Back")
            self.assertEqual(s.route, Route())
            await s.view.dispatch(i, "app", "Settings")
            await s.view.dispatch(i, "nav", "Refresh")
            self.assertEqual(other.route, Route())
            for btn in s.view.children:
                if getattr(btn, "label", "") == "Erase account":
                    await btn.callback(i)
                    self.assertIsInstance(
                        i.response.send_modal.await_args.args[0], Form
                    )
            with patch("main.actor", return_value=self.be), self.assertRaises(Denied):
                s.view.guard(i)
            s.expires = time.monotonic() - 1
            with self.assertRaises(Denied):
                s.view.guard(i)
            self.assertTrue(
                all(
                    isinstance(c, (discord.ui.Button, discord.ui.Select))
                    for c in s.view.children
                )
            )
        await client.close()

    def test_malformed_and_media(self):
        for value in ("123", "2024-01-01 00:00"):
            with self.assertRaises(Denied):
                moment(value)
        with self.assertRaises(Denied):
            clean("\x00", 12)
        with self.assertRaises(Denied):
            prepare_media(b"not a photo", True)
        with self.assertRaises(Denied):
            prepare_media(b"not audio", False)
        f = io.BytesIO()
        Image.new("RGB", (50, 50)).save(f, "PNG")
        self.assertEqual(prepare_media(f.getvalue(), True)[0], "keepsake.jpg")


if __name__ == "__main__":
    unittest.main()
