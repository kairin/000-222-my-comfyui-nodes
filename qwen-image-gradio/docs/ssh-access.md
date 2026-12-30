# Use the Gradio app from your own computer only (SSH)

Written 2026-12-20 for colab CLI 0.8.1 and OpenSSH 9.6. Not yet tested on a real Colab runtime.

This is the main way to use the app. The launcher `qwen-image-gradio/tools/colab_ssh_launch.py` runs on your own computer. It makes a Colab GPU runtime with the colab CLI, runs the Gradio notebook there, and opens an SSH tunnel. The app is then at `http://localhost:7860` in your browser, on your computer only. When you stop the launcher, it stops the runtime.

The browser way: open the notebook in Colab and run all the steps. Step 9 then prints an https link (`ACCESS = 'https'`, the default) that opens the app in its own browser tab. That link can be reached from the internet, so the app asks for a user name and password (user `qwen`, and your Colab secret `QWEN_APP_PASSWORD` or a new random password shown with the link). The SSH way makes no link at all: only your own computer reaches the app.

## Who can reach the app

- On the Colab machine, the app listens on `127.0.0.1` only (step 9 with `QWEN_ACCESS=ssh`). Nothing outside the machine can connect to it directly.
- On your computer, the tunnel listens on `127.0.0.1` only (`-L 127.0.0.1:PORT:...`). Other computers on your network cannot connect to it.
- The tunnel goes through `colab ssh --proxy-mode`. That command uses your colab CLI sign-in (your Google account) to reach the runtime. Without that sign-in there is no way in.
- Other programs and other users on your own computer can open `http://localhost:PORT` too, like any local web page.

### Is it "https"?

The traffic between your computer and the Colab machine is encrypted twice: SSH encrypts everything in the tunnel, and the colab CLI carries the SSH connection over a WebSocket. The colab CLI source (`colab_cli/commands/ssh.py`, `_build_ws_url`) uses `wss://` (WebSocket over TLS) when the runtime's address from the Colab server is `https`, and `ws://` if it is not. The help text and the README say "over WebSocket" and do not say whether it is TLS.

The last step, from the tunnel to your browser, is `http://localhost:PORT`. That traffic never leaves your computer.

A local `https://localhost` address would need a self-signed certificate (Gradio's `ssl_certfile` and `ssl_keyfile` options). Your browser would show a certificate warning, and it would add no protection, because that traffic stays on your computer. So the launcher does not do it. (This is an open question for the owner.)

## One-time setup

1. Install the colab CLI: `uv tool install google-colab-cli`. Then run `colab sessions` once. If the colab CLI asks you to sign in, use your Google account.
2. Install the SSH client. On Ubuntu: `sudo apt install openssh-client`.
3. Make an SSH key if you do not have one: `ssh-keygen -t ed25519`. Colab refuses RSA keys. The colab CLI sends the public key (`~/.ssh/id_ed25519.pub`, else `~/.ssh/id_ecdsa.pub`) to the runtime. Use `--identity` for another key.

## Run it

From the repository root:

```
uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py --dry-run
uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py
```

`--dry-run` prints every command in order and runs nothing. Read it first.

The real run does this:

1. It checks `colab`, `ssh`, your SSH key and the port on your computer.
2. It downloads the released notebook from GitHub (the file that `LATEST_GRADIO_NOTEBOOK.txt` names). With `--notebook FILE`, your file must have the same version, or the launcher stops. Nothing is started on Colab before this check.
3. It shows `colab sessions` and `colab usage`, then makes the runtime: `colab new --gpu A100 --high-mem`.
4. `colab drivemount`: approve Google Drive access. It prints a link and can open your browser. Use the same Google account. If it asks, press Enter in the terminal.
5. It uploads the checked notebook file and runs the notebook's code cells one by one (steps 0 to 9) with `colab exec`. Step 8 downloads about 31 GB to the Colab disk (about 10 minutes in the 2026-12-20 test).
6. When step 9 says the app is ready, the launcher checks over SSH that the app answers, then opens the tunnel and prints a box like this:

```
 The app is ready. Open  http://localhost:7860  in your browser on this computer.
```

Keep the terminal open while you use the app.

### Names and ports are automatic

- The launcher names the runtime itself (`qwen-DATE-TIME`) and writes the name to `~/.local/state/qwen-colab-ssh/last-session.json`. `--reconnect` and `--stop` read it, so you do not type a name.
- The name in that file is only a hint. `colab sessions` (what the Colab server says) decides. If the named runtime is not listed, the launcher says so. If exactly one other runtime is listed, it uses that one and says which. If several are listed, it lists them and asks for `--session NAME`. Runtimes shown as `[?]` (for example, runtimes started in the browser) cannot be controlled by the colab CLI, so the launcher skips them.
- `--session NAME` with the name of a GPU runtime that `colab sessions` lists: the launcher uses that runtime instead of making a new one, and stops it at the end. It refuses a CPU runtime (step 1 needs a GPU).
- Port on your computer: 7860. If another program uses 7860, the launcher picks a free port and prints the address with that port. `--local-port PORT` asks for one port (the launcher stops if it is in use).
- Port on the Colab machine: the launcher reads it from the app's log line `Running on local URL: http://127.0.0.1:PORT` (step 9 uses 7860).

## Costs

The runtime bills from `colab new` until it is stopped, also while nobody uses the app. To see the rate, run:

```
colab usage
```

`Usage rate` is what all your running runtimes cost now, in compute units per hour. `Current balance` is what you have left. `Active assignments` is the number of runtimes that bill now. The launcher shows `colab usage` before it makes the runtime, just after, and after it stops it. This document does not give numbers: read them from `colab usage`.

The launcher stops the runtime after `--max-hours` (default 4 hours, counted from `colab new`). `--max-hours 0` means no limit.

## How to stop

- Press Ctrl+C in the launcher's terminal. The launcher closes the tunnel, stops the runtime and checks that it is gone. A second Ctrl+C cannot interrupt this.
- The launcher also stops the runtime on every other exit: an error in any step, the time limit, closing the terminal (SIGHUP), `kill` (SIGTERM), or the tunnel or the runtime going away.
- From another terminal: `uv run --no-project python -I qwen-image-gradio/tools/colab_ssh_launch.py --stop`. It finds the runtime the same way as `--reconnect` and stops it.
- Only `kill -9` (or a crash of your computer) skips the stop. Then run `--stop`, or `colab stop -s NAME` (the name is in `colab sessions` and in the state file).

### How the release is confirmed

After `colab stop`, the launcher runs `colab sessions` and `colab usage`. The release is confirmed only when `colab sessions` no longer lists the runtime and `Active assignments` in `colab usage` counts no more than the other runtimes still listed. The launcher then prints a box that starts with `Release confirmed`. If it cannot confirm this, it prints a WARNING box with the commands to run, and exits with code 3. Then the runtime may still bill: run `colab stop -s NAME`, `colab sessions` and `colab usage` yourself.

Exit codes: 0 = the time limit, or `--stop` done; 1 = an error, or the app, the tunnel or the runtime ended; 2 = a check failed before anything was started or changed; 130 = Ctrl+C; 3 = the release was not confirmed.

## If the tunnel or the runtime goes away

- If the tunnel closes and `colab sessions` still lists the runtime, the launcher opens the tunnel again (at most 3 times). The app keeps running on the runtime, so the models are not downloaded again.
- The Colab server can release a runtime on its own (this was seen on 2026-12-20 with an idle CPU runtime). Then `colab sessions` no longer lists it. The launcher says so, shows `colab usage`, and ends. The app was on that runtime, so it is gone too.
- The launcher starts `colab ssh --proxy-mode -s NAME` only right after `colab sessions` lists NAME. That command makes a NEW runtime (which bills) when NAME is unknown.
- If the launcher itself ended without stopping the runtime (`kill -9`), `--reconnect` opens only the tunnel again, to the runtime where the app still runs. When it ends, it stops that runtime too.

### `--rm` (off by default)

`--rm` adds `--rm` to `colab ssh --proxy-mode`: then the proxy stops the runtime as soon as the tunnel ends, for any reason (also a short network break). The launcher stops the runtime at the end anyway, so `--rm` is only extra safety. The cost: with `--rm`, a dropped tunnel cannot be opened again, and the next run downloads the models again (about 31 GB, about 10 minutes in the 2026-12-20 test).

## Limits

- **Drive access at the terminal.** `colab drivemount` needs you at the terminal to approve access. The launcher cannot run unattended.
- **No Colab secrets.** A runtime made by the colab CLI cannot read Colab secrets such as `HF_TOKEN`. Step 4 waits about 10 s, then downloads without a token (the model and the LoRAs are public). The launcher never passes a token: `colab exec --env` values are written in plain text to the colab CLI history file (`~/.config/colab-cli/history`). How to give a token is an open question.
- **Runtimes made by the colab CLI only.** A runtime started in the browser has no SSH. In the browser, use the https link (`ACCESS = 'https'`, the default).
- **Drive free space.** Step 8 reads your Drive free space through a browser sign-in, which a CLI runtime cannot show. So by default (`--drive-space-check stop`) step 8 stops if it must write to Drive. Run the notebook once in the browser first (it puts the VAE files on Drive), or use `--drive-space-check off` (no free-space check, with a warning).
- **Version check.** Step 0 cannot read the notebook from a browser page here. The launcher uploads the checked notebook file and sets `QWEN_NOTEBOOK_FILE` to its path, so step 0 compares that file with GitHub. If step 0 stops, the launcher stops and releases the runtime.
- **Host keys.** Every runtime has a new SSH host key, so the launcher uses the official Colab form: `StrictHostKeyChecking=no` and `UserKnownHostsFile=/dev/null`. The colab CLI sign-in decides which runtime you reach. Nothing is written to `~/.ssh/known_hosts`.
- **SSH connections.** The runtime limits how many SSH connections it accepts. After a dead connection, the next one can get HTTP 429. The launcher then tries again with `--force`, which ends the old SSH connections on the runtime.

## Optional: your own `~/.ssh/config`

The launcher does not read or change `~/.ssh/config` (it runs `ssh -F /dev/null` and gives every option on the command line). If you want to open the tunnel by hand, the official Colab form for a one-off command is:

```
ssh -o ProxyCommand="colab ssh --proxy-mode -s my-session" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null root@colab-runtime
```

and for `~/.ssh/config`:

```
Host colab
  User root
  ProxyCommand colab ssh --proxy-mode -s colab
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
```

For this app, add the forward, and use the runtime's real name (see `colab sessions`):

```
Host qwen-colab
  User root
  ProxyCommand colab ssh --proxy-mode -s NAME
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  LocalForward 127.0.0.1:7860 127.0.0.1:7860
  ExitOnForwardFailure yes
  ServerAliveInterval 30
```

Then `ssh -N qwen-colab`. Warning: with `-s NAME`, `colab ssh --proxy-mode` MAKES a new runtime (which bills) when NAME is not a known session. Check `colab sessions` first, and stop the runtime yourself when you are done.

## Options

| Option | Meaning |
| --- | --- |
| `--dry-run` | Print every command in order. Run nothing. |
| `--reconnect` | Open only the tunnel again, to the runtime where the app still runs. |
| `--stop` | Stop the runtime and confirm it is gone. |
| `--session NAME` | The runtime name. Default: automatic (see above). |
| `--gpu A100` | The GPU type: T4, L4, G4, H100 or A100. |
| `--no-high-mem` | Do not ask for the high-RAM machine shape. |
| `--ref 'release-v-*'` | Follow the highest numbered stable release. Use a published `release-v-X.Y.Z` tag to repeat a version, or `--ref preview` for the review branch. The launcher resolves the commit before creating a runtime. |
| `--notebook FILE` | Run this local notebook. It must have the released version. |
| `--local-port PORT` | The port on your computer. Default: 7860, or a free port. |
| `--identity KEY` | The SSH key. |
| `--drive-space-check stop` | `stop` (default) or `off`. See Limits. |
| `--max-hours 4` | Stop the runtime after this many hours at the latest. |
| `--rm` | Let the SSH proxy stop the runtime when the tunnel ends. |
| `--idle-timeout 1800`, `--ready-timeout 1800` | Stop if a step prints nothing for this long, or if the app is not ready after this long (seconds). |
| `--run-dir DIR` | The folder for the log and the cell files. Default: `~/.local/state/qwen-colab-ssh/runs/NAME/` (the log is `launcher.log`). |

## Troubleshooting

- `HTTP 429`: another SSH connection holds the runtime. The launcher retries with `--force`. By hand: `colab ssh -s NAME --force -- true`.
- `HTTP 400` about the key: Colab refuses RSA keys. Make an ed25519 key (`ssh-keygen -t ed25519`).
- `port ... is in use`: another program uses that port on your computer. Leave out `--local-port`, and the launcher picks a free port.
- "Unable to connect" in Firefox at `http://0.0.0.0:7860`: that address is inside the Colab machine. Use the `http://localhost:PORT` address that the launcher prints.

## Sources

colab CLI 0.8.1: `colab ssh -h`, `colab readme`, `colab skill`, and its source (`colab_cli/commands/ssh.py`, `commands/session.py`, `commands/execution.py`, `common.py`, `consumption.py`). The colab CLI README on GitHub (`googlecolab/google-colab-cli`). The official SSH examples (one-off command and `~/.ssh/config`) are from Colab's "Connect via SSH" documentation, as the owner pasted them. colabtools (`google/colab/auth.py`, `drive.py`, `userdata.py`). Gradio 6.34.0 `launch()` (the version in `qwen-image-gradio/uv.lock`).
