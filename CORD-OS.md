# CORD OS

Open `/os` inside a server. The switchboard, item lists and navigation buttons operate on one private Discord message. A desktop lasts 12 minutes. Opening another desktop in the same server replaces the first. Accounts, drafts and collections persist after the session ends.

## Run the bot

Use Python 3.11 or later and a Discord bot application. In the Discord Developer Portal, configure a Guild Install with the `bot` and `applications.commands` scopes. Allow View Channel, Send Messages, Embed Links and Attach Files in the channels where members will use the app. Members need Use Application Commands. Leave all privileged gateway intents off.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cord-os.txt
python main.py
```

Supply `DISCORD_TOKEN` through the process environment or your host’s secret settings before running the last command. The bot reads environment variables directly. The existing website has a separate configuration.

| Variable | Purpose |
| --- | --- |
| `DISCORD_TOKEN` | Required bot token from the Discord Developer Portal |
| `CORD_DB` | SQLite file path, default `cord-data/cord.sqlite3`. Mount this directory on persistent storage. |
| `CORD_GUILD_ID` | Optional server ID for development command registration. Omit for global commands. |

## Inside the desktop

| Application | What members can do |
| --- | --- |
| Mailbox | Enable **Accept letters** in Settings to appear in the local recipient list. Compose a draft, choose Linen, Blueprint or Rose, then send or schedule it. File a received envelope in the archive, reply to an accepting sender, or delete it from the tray. |
| Homepage | Write a biography, interests, status and favorites. Choose a page theme independently of the desktop theme. Publish the page and open the guestbook separately. Members can remove their own signatures and page owners can remove entries. |
| Memories | Preserve text, dates and manually copied messages. Use `/keepsake` for a private photograph. Create a shared notebook, invite a member who allows invitations, and contribute after joining. Leaving moves that member’s contributions to their private Memories. |
| Time Capsule | Seal a message until a UTC date. Its label and opening date are visible. Reading and exporting the account both withhold sealed contents. |
| Bottle | Join the local ocean, cast a note and discover unread notes. Cross-server discovery requires opt-in on both ends. Authors can invite a single anonymous reply per finder. Finders can block or report authors, and authors can block or report replies. **Manage Server** members review reports under Settings in the author’s server. |
| Community Database | Browse and search titles, categories and text. Members with **Manage Server** can create, update and remove entries. |
| Radio | Publish a short text broadcast or use `/airwave` to upload Ogg Opus audio. Browse station archives and subscribe to build a private reading list. |
| Settings | Change themes, the desktop mail indicator and server-specific permissions. Manage account-wide blocks, export data as a ZIP or erase the account across servers. |

## Storage and delivery

- All dates entered in forms use UTC and the format `YYYY-MM-DD HH:MM`. Discord displays stored dates in each reader’s timezone. A postmarked envelope becomes visible when due, even across downtime. Revoking mail consent or blocking the sender before delivery returns the envelope to drafts.
- Delivery happens inside the desktop. Refresh an open tray or capsule to see newly available content. Radio and mail use voluntary in-app discovery. The bot sends no DMs or subscription pings.
- Photographs support JPEG, PNG and WebP up to 12 megapixels and are resized and re-encoded as JPEG. Uploads have a 2 MB input limit and each account has 6 MB of attachment storage and up to 2,000 authored records. ZIP exports fit within a 9.5 MB upload budget. Anonymous blocks appear as numbered records.
- SQLite WAL transactions recover interrupted writes. On startup an integrity check rejects a damaged database. Back up the database using SQLite’s backup API, or stop the bot cleanly before copying its data directory. Restore a verified backup if integrity checks fail. Sealed capsules are access-controlled within the application. The database operator can read the storage file.
- Shut down with Ctrl+C. After a restart use `/os` to open a fresh desktop. Discord controls the client font, component layout and global command propagation.

## Verify locally

```sh
python -m unittest discover -s tests -v
```

The suite uses temporary SQLite databases and discord.py components with mocked interaction responses. A live server smoke test requires a bot token, two consenting test members and a server installation.
