# NeuroWatch Detect (nw-detect)

[![CI](https://github.com/ttheekw/Neurowatch-Detector/actions/workflows/ci.yml/badge.svg)](https://github.com/ttheekw/Neurowatch-Detector/actions/workflows/ci.yml)
[![Release](https://github.com/ttheekw/Neurowatch-Detector/actions/workflows/release.yml/badge.svg)](https://github.com/ttheekw/Neurowatch-Detector/releases/latest)

The object detection plugin for [NeuroWatch](https://github.com/ttheekw/Neurowatch): it finds
the objects its model knows (the built-in model's 80 everyday classes: people, cars, dogs, bags and
more) in your cameras' video, and you choose which to report. Each object it finds of a class
you choose is its own NeuroWatch event, with a labelled box around each object on the live wall.
Events work like any other: the Events tab, alerts, event-based recording, and Home Assistant
through NeuroWatch's MQTT settings.

NeuroWatch sends it the cameras' compressed H.264/H.265 video (or pictures the recorder already
decodes for a screen); the plugin decodes and analyses the video itself, on the CPU, with a small
[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) model (Apache-2.0) built in. There is no
native AI runtime to install: inference runs on [tract](https://github.com/sonos/tract), a
pure-Rust ONNX runtime. On Windows a DirectX 12 graphics card (NVIDIA, AMD or Intel) runs it instead,
with nothing to install; other accelerators need an ONNX Runtime you set up
([Where the model runs](#where-the-model-runs)). Apache-2.0, like NeuroWatch.

NeuroWatch's packages don't include this plugin. In NeuroWatch versions with one-click setup, an
administrator installs it from NeuroWatch's **Plugins** page with one click: see
[Install from NeuroWatch](#install-from-neurowatch-one-click). Otherwise install it from the
[downloads](#download) below, then add it in NeuroWatch under **Plugins → Add Plugin → Local** and
approve its key. Either way it runs in **local mode**, with no daemon command or socket to
configure (one-click setup and the installers start it for you);
[remote mode](#remote-mode-optional) and [access codes](#access-codes) are optional.

### Why a separate program

Recording is the one job a recorder must never fail at, and AI detection is its heaviest and most
often changed part. So NeuroWatch keeps detection out of the recording process:

- **A crash never stops recording.** If `nw-detect` stops, NeuroWatch reports the plugin offline
  and keeps recording every camera.
- **A slow detector never holds up recording.** It reads the video through its own bounded queue;
  when it falls behind, it skips pictures instead of making the camera or recording wait.
- **Update or switch it off at any time** without restarting the recorder or interrupting
  footage.
- **Run it somewhere else.** It can run on another computer, connected over encrypted QUIC or
  TLS, so a busy recorder does not have to do the detection.

## Install from NeuroWatch (one click)

In NeuroWatch versions with one-click setup:

1. In NeuroWatch, open **Plugins** (administrators only).
2. On **NeuroWatch Detect**'s card, click **Install and Enable**.

NeuroWatch downloads the latest release from this repository, checks it against the release's
signed `SHA256SUMS` (the checks in [Check a download](#check-a-download)), installs it for your
account and starts it, then adds and approves it. It is approved only when every check passes.
Then bind cameras on the plugin's page and choose, per camera, which classes to report.

If you already installed Detect by hand, the card offers **Enable** instead, which adds and
approves that copy. For a copy NeuroWatch installed, the card also offers **Check for Update**,
**Update**, **Reinstall** and **Uninstall**; a copy installed by hand is updated and removed the
way it was installed.

Installing by hand and adding with **Plugins → Add Plugin → Local** still works, as do
[remote mode](#remote-mode-optional) and [checking a download](#check-a-download) yourself.

## Download

To install by hand (or with a NeuroWatch version without one-click setup), download the package
for your system. The [release workflow](.github/workflows/release.yml) builds packages with
their own GStreamer and FFmpeg decoders. Each link below downloads that file from the latest
release; to build it yourself instead, see [Run from source](#run-from-source).

| System | Download |
|---|---|
| Windows 10/11 (64-bit), automatic startup | [nw-detect-windows-x86_64-setup.exe](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect-windows-x86_64-setup.exe) |
| Windows 10/11 (64-bit), portable/manual | [nw-detect-windows-x86_64.zip](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect-windows-x86_64.zip) |
| Ubuntu 22.04+, Debian 12+ (64-bit PC) | [nw-detect_amd64.deb](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect_amd64.deb) |
| Ubuntu 22.04+, Debian 12+ (ARM 64-bit) | [nw-detect_arm64.deb](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect_arm64.deb) |
| Fedora and other RPM systems (64-bit PC) | [nw-detect.x86_64.rpm](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect.x86_64.rpm) |
| Fedora and other RPM systems (ARM 64-bit) | [nw-detect.aarch64.rpm](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect.aarch64.rpm) |
| Arch Linux | [nw-detect-x86_64.pkg.tar.zst](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect-x86_64.pkg.tar.zst) |
| Any other Linux (64-bit PC), portable/manual | [nw-detect-linux-x86_64.tar.gz](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect-linux-x86_64.tar.gz) |
| Any other Linux (ARM 64-bit), portable/manual | [nw-detect-linux-arm64.tar.gz](https://github.com/ttheekw/Neurowatch-Detector/releases/latest/download/nw-detect-linux-arm64.tar.gz) |

Older versions, release notes and `SHA256SUMS`: [all releases](https://github.com/ttheekw/Neurowatch-Detector/releases).
Linux packages target glibc 2.35 or newer and require the host's GLib and standard runtime
libraries (installed automatically by native packages). The release workflow checks ARM builds
in Ubuntu 22.04, Debian 12/13 and Fedora containers; 64-bit Raspberry Pi OS (bookworm) meets the requirement but has not been
tried on a Pi. For a camera's **V4L2 (ARM boards)** decoder the Linux packages carry GStreamer's V4L2
decoders: the stateful `v4l2h264dec`/`v4l2h265dec` (a Raspberry Pi 4's H.264), and the stateless
`v4l2slh264dec`/`v4l2slh265dec` (a Pi 4's or Pi 5's H.265) when the bundled GStreamer was built with them
(`--check` lists the ones found). The releases' GStreamer has no stateless ones yet, so a Raspberry Pi 4 or 5
decodes H.265 on the CPU, and the camera's status says so: H.264 uses less of the processor.

### Install

```sh
sudo apt install ./nw-detect_amd64.deb          # Ubuntu, Debian
sudo dnf install ./nw-detect.x86_64.rpm         # Fedora
sudo pacman -U nw-detect-x86_64.pkg.tar.zst     # Arch Linux
sha256sum -c SHA256SUMS --ignore-missing        # optional: check the download
```

**Linux packages:** install to `/opt/nw-detect`, put `nw-detect` on the PATH, and install a
systemd user service. It starts in existing user sessions at installation and at subsequent
sign-ins, and restarts if it crashes. It runs as your account, using the default private local
socket that NeuroWatch's local discovery scans. No `--listen` command or `systemctl enable`
step is required. A systemd user session is required for automatic startup.

**Windows installer:** run the setup executable. It installs for your account, starts the
daemon without a console window, and adds a sign-in shortcut. The default local named pipe
is available to NeuroWatch's local discovery. Uninstalling removes the shortcut and stops
that installed copy; upgrades preserve its identity.

**Portable downloads:** extract the tarball or ZIP and run `nw-detect/nw-detect` on Linux or
`nw-detect\bin\nw-detect.exe` on Windows. These are the manual option and do not install startup
entries. `nw-detect --check` checks the bundled decoders.

### Check a download

`SHA256SUMS` lists every file of a release, and the release workflow signs it with
[Sigstore cosign](https://docs.sigstore.dev/cosign/signing/overview/). No signing key is stored
anywhere: the signature, certificate and transparency-log proof are in
`SHA256SUMS.sigstore.json` beside it. Download both next to the package, then, with cosign 3
or newer:

```sh
sha256sum -c SHA256SUMS --ignore-missing
cosign verify-blob --bundle SHA256SUMS.sigstore.json \
  --certificate-identity-regexp '^https://github\.com/ttheekw/Neurowatch-Detector/\.github/workflows/release\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  SHA256SUMS
```

The first command shows the file is the one the release lists; the second that the list was
made by this repository's release workflow for a version tag. NeuroWatch's one-click setup makes
both checks itself, offline, before it installs anything.

### Local mode (default)

The daemon listens locally by default and is found in NeuroWatch's **Plugins → Add Plugin →
Local**; no address needs entering. Approve it (check the key fingerprint it prints) and bind
cameras there; one-click setup adds and approves it for you. Local discovery does not bypass the
app's approval or camera-binding controls. It runs beside NeuroWatch Motion, a separate plugin
too, each with its own socket. No network port is opened by the installers.

### Remote mode (optional)

On the remote computer, run a separate daemon with an explicit network listener (open UDP
port 7690, or TCP for `tls:`), give it its own persistent identity and an access code file (see
[Access codes](#access-codes)):

```sh
nw-detect --listen quic:0.0.0.0:7690 --identity ~/.local/state/nw-detect/remote.key \
    --access-codes ~/.local/state/nw-detect/codes.json
```

A recorder needs nothing but the address to use the daemon (it proves only its own key), so on an
address other machines can reach the daemon refuses to start without `--access-codes`. Add
`--open` to serve every recorder that connects instead.

In NeuroWatch open **Plugins → Add Plugin → URL**, enter `quic://that-computer:7690`, check that
the fingerprint shown matches the one the daemon logs, and approve it. Then bind cameras on the
plugin's page. Keep the identity file: a new key needs approving again. `tls:` works where UDP is
blocked.

## Run from source

Install Rust 1.88 or newer, a C/C++ build toolchain, pkg-config, and GStreamer development
libraries. On Ubuntu 24.04:

```sh
sudo apt-get update
sudo apt-get install -y build-essential pkg-config libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly gstreamer1.0-libav
```

Source builds run in the foreground unless you arrange startup yourself; the native installers
provide automatic startup. On Windows, use an MSVC developer shell and GStreamer's MSVC runtime and development
installation; set `GSTREAMER_1_0_ROOT_MSVC_X86_64`, add its `bin` directory to `PATH`, and
set `PKG_CONFIG_PATH` to its `lib/pkgconfig` directory.

```sh
cargo build --release --locked
target/release/nw-detect --check
# Default: private Unix socket, or local Windows named pipe.
target/release/nw-detect
# Remote encrypted transport with a persistent identity (and access codes, or --open):
target/release/nw-detect --listen quic:0.0.0.0:7690 --identity /private/path/detect.key \
    --access-codes /private/path/codes.json
# Encrypted fallback when UDP is blocked:
target/release/nw-detect --listen tls:0.0.0.0:7690 --identity /private/path/detect.key \
    --access-codes /private/path/codes.json
# Loopback development:
target/release/nw-detect --listen tcp:127.0.0.1:7690
```

The two required analytics libraries are included under [`vendor/`](vendor/README.md), so
building from source does not require a NeuroWatch checkout. Use GStreamer >=1.24 with
h264parse/h265parse and gst-libav (the release packages bring their own). When a sibling
NeuroWatch checkout is present, a binary started by hand can use that checkout's release GStreamer
(`.cache/gstreamer-sdk-<newest>`, from `scripts/install_gstreamer_dev_sdk.sh`) when it is there,
as NeuroWatch runs its backend: Ubuntu 24.04's GStreamer 1.24.2 logs a
`gst_mini_object_unref` critical for every picture the analysis skips. `NW_GSTREAMER_SDK=0`
keeps the system's, a directory names another SDK; a set `GST_PLUGIN_SYSTEM_PATH_1_0` wins. Each camera's **Video decoder**
setting (Automatic, VA-API, NVIDIA NVDEC, Intel Quick Sync, V4L2 or CPU; Direct3D on Windows)
names the decoder used. Automatic tries VA-API, NVDEC, Direct3D 11, then V4L2, as NeuroWatch
does; a choice that cannot be used, or a hardware decoder with no picture after 10 s, moves on
and ends on the CPU, with the reason in the camera's status. VA-API is refused on GStreamer
1.24.0–1.24.5 (it leaks). A hardware decoder that worked but fails twice within 10 minutes (an error
from the decoder itself, or no picture for 10 s while video arrives) is given up the same way; a
stream restart or format change never counts against it. `--hardware-decoding` is ignored.
**Scaling on the GPU:** a hardware decoder's picture is shrunk to the analysis size while it is
still in GPU memory, and only the small picture is downloaded (VA-API: `vapostproc`; NVDEC:
`cudaconvertscale` + `cudadownload`; Direct3D 11 / 12: `d3d11convert` / `d3d12convert` + the matching
`…download`). Quick Sync, V4L2 and the older `vaapi*`/`msdk*` decoders, the CPU decoder and the
pictures NeuroWatch already decoded (in system memory) scale on the CPU. The GPU scaler is optional
and per camera: one that is not installed is never used, a video that is not larger than the
analysis size is not sent through it, and one that fails to start, gives no picture in 10 s or keeps
failing is dropped for that camera (until its Video decoder setting changes) while the same
decoder carries on with CPU scaling. The camera's status says who decoded, where the model runs
and how long a picture takes (the average of the last 16), and who scaled, for example
`VA-API (Intel, AMD) · CPU detection 40 ms/picture · scaled down on the GPU` or
`CPU (software) · CUDA detection 6 ms/picture · scaled down on the CPU`, with the reason for
a fallback (for example "Scaling on the CPU: vapostproc could not scale this video") in its detail. `--check` lists the hardware decoders and the GPU scalers found. Preserve the identity file across restarts. Unix
socket directories are private (0700), sockets and secret files owner-only (0600); Windows uses
local named pipes and DPAPI-protected keys. QUIC binds its TLS certificate to the same plugin key.
The host must approve that key and permissions before sending media or credentials.

A copy you install yourself is started by its installer (or by you), not by the recorder;
NeuroWatch starts, updates and removes only a copy it installed itself with
[one-click setup](#install-from-neurowatch-one-click). Up to 1024 camera bindings may be attached
per session, subject to actual CPU/decoder capacity; callbacks and media are bounded.

## Access codes

Without a code file, every recorder that reaches the daemon may use it: the recorder approves
the plugin's key, but the plugin does not approve recorders. That is fine for the local socket
(this user only); on a network address the daemon needs `--access-codes`, or `--open` to say
that everyone is welcome. To admit only recorders that know a code, and only so many at a time,
write a code file and start the daemon with it:

```sh
target/release/nw-detect access-codes add /private/path/codes.json site-a --max-connections 10
# prints a new random code once; or bring your own:
echo "$CODE" | target/release/nw-detect access-codes add /private/path/codes.json site-b \
    --max-connections 2 --code-stdin
target/release/nw-detect --listen quic:0.0.0.0:7690 --identity /private/path/detect.key \
    --access-codes /private/path/codes.json
```

The file never holds a code: only a random salt and, per code, its PBKDF2-HMAC-SHA256 hash
(600,000 rounds), its name and its limit. It is written owner-only (0600). `access-codes list`
shows names and limits, `limit PATH NAME N` changes a limit and `remove PATH NAME` removes a
code. Giving an existing name a new code with `add` replaces the old one.

A recorder sends its code as the plugin's vendor credential (NeuroWatch: Plugins → Vendor
Credential…). Each connected recorder holds one place under its code from sign-in until it
disconnects; probes from the Add Plugin dialog take none. A missing or unknown code is refused
with `ACCESS_CODE`, one over the limit with `CONNECTION_LIMIT`; NeuroWatch shows the message on
the plugin's page and tries again every 2 s, so it gets in once a place is free.

- **Edits apply while running.** The daemon reads the file again every 2 s. A removed code, or
  a name given a new code, disconnects the recorders using it; a lowered limit disconnects the
  newest connections above it. A file that is broken, missing or unreadable keeps the list in
  force (one warning per version of the file); at start it stops the daemon instead of serving
  everyone.
- **Lost recorders give their place back.** NeuroWatch pings every 5 s; a connection silent for
  15 s (a lost network can leave one open for minutes) is closed and its place freed.
- **Guessing is slowed.** After 5 wrong codes within a minute, each further refusal is answered
  250 ms later than the one before (at most 5 s), whoever sends it. A correct code is never
  delayed.
- **Restarts start from zero.** Places are kept in memory only: after a restart every recorder
  reconnects within seconds and is counted again. If more recorders share a code than its
  limit, which of them get in after a restart is first come, first served.

## What it reports, and its settings

Bind a camera in **Plugins** (NeuroWatch or the web portal), then set, per camera:

| Setting | Default | What it does |
|---|---|---|
| What to detect | Person, Car | Which of the model's classes to look for. Per class: **Confidence** (10–95%, starting at 50%: a single sighting below it is ignored), **Alert** (on for Person and Car: its events are alerts; off: detections, recorded and listed but never sending alerts) and, under **Fine-tune**, **Confirmed at** (*Automatic*: it follows Confidence, 70% at 50% or more, 42% at 30%, 28% at 20%; see below), smallest and largest box (% of the picture) and narrowest and widest box (width ÷ height). NeuroWatch versions that do not know this layout show the alerts as a list of their own, **Alerts for** |
| Minimum duration | 1 s | An object counting for less is not reported. When pictures are further apart than this, one it counts on is enough |
| Ends after | 10 s | An object's event ends once it has not counted this long |
| Stationary after | 10 s | An object that has not moved this long no longer starts or keeps an event (0: never) |
| One sighting is enough at | 0 (never) | 50–99%: a single sighting this sure starts an event at once, without *Minimum duration* or an area's *pictures in a row*. For a slow model that may see a passing car only once; it gives more false events. It never goes below *Confirmed at*, and an area's time and speed still apply |
| Pictures analysed per second | 2 | More catches quick visits and uses more processor |
| Warn below (pictures per second) | 1 | The camera is shown as slow, with a warning, while fewer are analysed (averaged over half a minute). 0.5 is one picture every two seconds; 0 never warns |
| Keyframes only (low CPU) | off | About one picture every one or two seconds |
| Detect when there is motion | off | Saves processing on still pictures when there are no objects to follow |
| Run detection on | Automatic | What runs the model for this camera: the CPU, an NVIDIA GPU (CUDA or TensorRT), Intel hardware (OpenVINO) or a graphics card on Windows (DirectML); see [Where the model runs](#where-the-model-runs). One that cannot be used leaves detection on the CPU, and the status says why |
| Processor threads | 0 | How many threads look at one picture on the CPU (0: as the plugin was started, normally one) |
| Video decoder | Automatic | Hardware decoders first, falling back to the CPU |
| Watched areas | whole picture | Watched and ignored areas; an object is where it stands (the middle of its box's bottom edge). Each area can apply to chosen kinds of object (every kind when none are chosen). Per watched area: confidence, confirmed at, smallest and largest box per kind, time in the area, pictures in a row (3), minimum speed (with the real side lengths of a 4-corner area on the ground), and whether events and alerts need it |
| When it runs | Always | Always, or only at chosen times of the week; see [When it runs](#when-it-runs) |

**An area's own confidence and sizes.** Under *Confidence and size here*, choose a kind of object
and set, for that area alone:

- **Confidence** and **Confirmed at**, as under *What to detect*. *As the camera* (0) keeps the
  camera's. A lower value finds more in a distant or dark area; a higher one makes fewer mistakes in
  a busy one.
- **Smallest** and **Largest** box, as percentages of the whole picture (from 0% to 100% unless
  set, in place of the camera's). For example, a distant gate may count people from 0.5% of the
  picture, while a driveway near the camera may count them from 3%.

Kinds without an entry use their limits under *What to detect*. In overlapping areas each area
checks its own limits. The camera's limits apply to objects outside the watched areas and to
counting objects anywhere on the picture. An object outside those limits can still be followed and
count in an area that accepts it, as long as it meets the area's other rules. Box width ÷ height
still comes from *What to detect*, and ignored areas still ignore the kinds they apply to.

An object standing in any ignored area that applies to its kind is ignored. For example, draw a
watched area over the driveway and an ignored area over a parking spot, choosing only Car under
**Applies to** for the ignored area. People walking across that spot can still raise events.

**How an object becomes an event.** Detect follows each object from picture to picture and
decides on each. It looks for an object where it was and, from its speed, where it should be by
now, so that a car stays one object when a slow model sees it seconds later at the other side of
the picture. After one sighting the speed is not known: then a box of about the same size and kind
further away is taken for it, but only when there is one choice. With several cars it does not
guess, and those start afresh.

1. **Confirmed:** the middle of its recent scores (missing scores count as zero until there are
   three) has reached its class's *Confirmed at* (or the area's own; *Automatic* follows the confidence, so lowering one is enough). One lucky sighting does not start an event,
   and one weak sighting does not end one. With *One sighting is enough at* set, one very sure
   sighting does.
2. **In a watched area:** it has stood in the area for the area's *pictures in a row*, for its
   *time in the area*, at least at its *minimum speed*, the area applies to its class, and
   its confidence and box size are ones the area allows.
3. **Raises an event:** with any area marked *Only record events from here*, only after it has been in
   one of them (it still counts after leaving if its box fits the camera's limits).
   Objects outside that fit the camera's limits are still followed and drawn, greyed
   until they count.
4. **Alert or detection:** an alert when its class has *Alert* on and, with any area marked
   *Only alert from here*, it has been in one of them; otherwise a detection. A detection
   becomes an alert when such an object comes. NeuroWatch's alert rules fire on alerts only.
5. **Stationary:** after *Stationary after* without moving, it no longer starts or keeps an event,
   and counts again once it moves. In an area with a time to stay a person keeps its event
   while there; anything else only until that time has passed. So a parked car ends its event;
   an area drawn where cars pass, not where they park, keeps parked cars out altogether.

Each object is its own event, of its class (its id, such as `person`, `car` or
`traffic_light`): three cars passing one after another are three events, even when the next comes
before the last has gone. The event lasts while its object counts; an object lost for a moment and
found again where it was, before its event ended, keeps its event. There are no counts. Drawings: `objects` (a box per followed
object labelled with its class and confidence, such as `Car 87%`, in its class colour while it
counts and grey while it does not, `· still` when stationary; on by default) and `zones`.

**How speed is measured.** One camera cannot see distance, so you give it: draw a 4-corner area flat
on the ground and enter the real length of each side in metres. The plugin works out the perspective
from those, follows the point where the object touches the ground, and divides the metres it moved
in the last 1.5 seconds by the time. It is an estimate, not a speed camera: a badly drawn corner, a
wrong length, a jumping box, a slope or few pictures a second (the default is 2) all show in it. It
only decides whether an object counts; the speed is not shown or saved. Without the four corners
and all four lengths, or with a single sighting, the speed is unknown and the limit is ignored.

**Classes come from the model.** NeuroWatch learns the class list from the plugin, so another
model brings its own classes; see [Your own models](#your-own-models).
Bindings saved by v0.1.1 (Report: people, vehicles, animals, one confidence) are converted on
load: vehicles become bicycle, car, motorcycle, bus and truck, animals bird, cat, dog, horse,
sheep, cow, elephant, bear, zebra and giraffe, each at the old confidence.

### Your own models

Add as many as 16 models of your own. They run beside the built-in one, on the same pictures, so
one camera can look for people with the built-in model and forklifts with yours.

In NeuroWatch, on the computer this plugin runs on: **Plugins** → **NeuroWatch Detect** → **Models** →
**Add Model…**. Choose the file and name it. The plugin checks it and loads it while it runs; the list
says **Ready**, or why the model can't be used. (This needs the NeuroWatch version that has the
Models list.) Or on the command line:

```bash
nw-detect models add forklifts.onnx --name "Site model"   # checks it, then copies it in
nw-detect models list
nw-detect models remove site_model
```

(The Linux packages install the program as `/opt/nw-detect/bin/nw-detect`.) A running plugin takes a
change in within seconds, without a restart; its cameras pause for a moment as NeuroWatch connects
again. With `--models DIR` it reads the folder only at start.

**Choose a camera's models** in its settings, in NeuroWatch and the web portal: under **What to
detect**, tick the models it uses, then what each looks for, with the same confidence, size, area and
alert settings as any other kind. A kind two models know is
listed twice, the added one with its model's name: `Person (Site model)`. Choose the one you want;
choosing both gives an event from each.

- **Formats:** ONNX exports of YOLOX, YOLOv5, v7, v8, v9, v10, v11, v12 and YOLO26 detection
  models, with a fixed square input (for example 640×640). Of these, YOLOX and YOLOv8 were tried
  with a real model; the others are read by their published output layout.
- **Names** come from the export itself (YOLO exports carry them), or from a
  [class file](models/README.md#class-file) beside the model or given with `--classes`. To rename a
  kind, edit `label` in the `.json` that `models add` names.
- **Cost:** a camera runs only the models it chose something of, one after the other. A 640×640
  model takes several times the built-in one's time; the camera's status shows the total. Pictures
  are analysed as wide as the largest chosen model needs (at most 1280 pixels).
- **A model that does not load** leaves the others running, and the cameras that chose it say why.
  Settings for its kinds are kept.
- **Where:** `~/.local/state/neurowatch/plugins/nw-detect/models` (Windows:
  `%LOCALAPPDATA%\neurowatch\plugins\nw-detect\models`), or `--models DIR`. Models are only added on the
  plugin's own computer: neither NeuroWatch nor its portal can make the plugin load a file. Add only
  models you trust, and check their licence.

`--model PATH` is different: it replaces the built-in model.

**Speed.** On the development PC (a laptop CPU) one picture takes about 40 ms with the built-in
YOLOX-Nano, so two pictures a second per camera use under a tenth of one core. This is a single
measurement, not a benchmark: run `nw-detect --check` to time it on your machine.
`--model PATH` loads a larger YOLOX export, such as YOLOX-Tiny, for better accuracy on small
objects at about three times the work; see [models/README.md](models/README.md).

**Detect when there is motion.** On a quiet camera this saves processor time by looking for
changes in the picture before running the model. It compares small blocks with a reference
picture so slow movement can add up, and runs the model at least every two seconds as pictures
arrive, even if no change was found. It keeps looking for two seconds after movement, while
any chosen object is being followed (even standing still), and until its event has ended.
Movement anywhere in the picture can wake the model. Watched and ignored areas still decide
what counts. Quick visits with very little visible change can still be missed between checks.
With keyframes two seconds apart, the regular check may already run on every one. Off, every
picture at the camera's analysis rate goes to the model as usual.

### Where the model runs

Each camera's settings choose it (**Run detection on**, in NeuroWatch and in the web portal), at once
and without a restart: the CPU detects until the device is ready. **Automatic** is what the plugin was
started with: `--device`, or `NW_DETECT_DEVICE` for a copy started without arguments. Cameras that
choose the same device share one copy of the model there. For the installed Linux service: `systemctl --user edit nw-detect`, add
`[Service]` with `Environment=NW_DETECT_DEVICE=cuda ORT_DYLIB_PATH=/path/to/libonnxruntime.so.1`,
then `systemctl --user restart nw-detect`.

| `--device` | Runs on | Needs |
|---|---|---|
| `auto` (default) | an accelerator ONNX Runtime can use (CUDA, else DirectML on Windows) when an ONNX Runtime library is found, else the CPU; on CUDA it moves to TensorRT by itself when TensorRT is installed (see below) | nothing: on Windows the graphics card is used when it can be, elsewhere it is the CPU unless you set up ONNX Runtime |
| `cpu` | the CPU, with tract | nothing |
| `cuda` | NVIDIA GPUs (Linux x86_64/ARM64, Windows) | NVIDIA driver, CUDA 12, cuDNN 9, ONNX Runtime's GPU package |
| `tensorrt` | NVIDIA GPUs through TensorRT | as `cuda`, plus TensorRT 10; the first start builds an engine for the GPU (minutes), kept under the plugin's state folder |
| `openvino` | Intel CPUs, GPUs and NPUs (x86_64 Linux and Windows) | an ONNX Runtime built with OpenVINO, and OpenVINO's runtime |
| `directml` | any DirectX 12 GPU (Windows) | nothing: the Windows packages include ONNX Runtime for it, which uses Windows' own DirectML |

`--help` lists the choices the build knows on that platform; the settings in the apps show only those
that can be used on that computer (`--check`: "Can be used here"). Beyond the CPU, only DirectML on
Windows is bundled. ONNX Runtime (1.18 or newer) is loaded when the plugin first describes its settings, from `--onnxruntime PATH`,
`ORT_DYLIB_PATH`, or `libonnxruntime.so.1` / `onnxruntime.dll` beside the program or in an
`onnxruntime/lib` folder beside its `bin/`. Before the accelerator is used, its answers on a test
picture are compared with the CPU's. **Detection never stops for it:** when ONNX Runtime or the
device cannot be loaded, its answers differ, or it fails three pictures in a row, detection carries
on on the CPU, the camera's status says so (`CPU detection 40 ms/picture (CUDA failed)`), and
the camera's page in NeuroWatch and the portal says it in plain words. The technical reason and what to
do (for example "no NVIDIA driver, or one too old for CUDA 12") are in the log and in `--check`. Saving the camera's settings tries
the device again. The library's path is not a setting in the apps, so nobody who can only change settings
can make the plugin load a file. ONNX Runtime's answers have been compared with tract's on its
CPU provider. DirectML has been tried on an NVIDIA GTX 1060 with Windows 11 (7 to 8 ms a picture, against
49 to 63 ms on that computer's CPU, 28 December 2026); the other accelerators have not been tried on real
hardware yet.

**TensorRT with Automatic.** TensorRT is faster than CUDA on the same GPU, but its first start
builds an engine for the model and the GPU, which takes minutes. Automatic never waits for that:

- It starts on CUDA, so detection works at once. When TensorRT 10 is installed, it builds the
  engine on a background thread of low priority (in half precision, FP16, when the GPU supports
  it), compares its answers with the CPU's, and then moves detection over to TensorRT. If the FP16
  engine does not build or its answers differ, it builds one in full precision (FP32) in the
  background before giving up. No picture is dropped: pictures already on CUDA finish there. The
  log says `Detection moved to TensorRT` and the camera's status changes from `CUDA detection` to
  `TensorRT detection`.
- The engine that agreed is kept in the `tensorrt` folder under the plugin's state folder, with a
  small record of the model, the GPU and the ONNX Runtime, CUDA and TensorRT libraries it was built
  for. On the next start, if all of them are still the same, Automatic loads TensorRT straight
  away (seconds). If anything has changed, it starts on CUDA and builds a new engine in the
  background. The start asks the GPU which it is for at most a second; if it has not answered by
  then, Automatic starts on CUDA and loads the kept engine in the background instead.
- If the engine kept from an earlier start does not load or does not agree, Automatic starts on
  CUDA in the same way and readies TensorRT again in the background on the same run (in full
  precision, if the kept FP16 engine ran but its answers differed).
- Without TensorRT, or if no engine builds or none agrees, detection stays on CUDA. Nothing is
  interrupted, and the log says why once.
- If CUDA has meanwhile failed over to the CPU, or the camera's settings were saved and the device
  was tried again, a finished engine is not used. Removing a model while its engine builds is
  safe: the build finishes on its own and is discarded.

A camera set to **NVIDIA GPU (CUDA)** or **NVIDIA GPU (TensorRT)**, or `--device cuda` or
`--device tensorrt`, works as before: CUDA stays on CUDA (with its own copy of the model on the GPU beside
Automatic's), and TensorRT builds its own engine (in
full precision) on its first start.

**Processor threads** in a camera's settings (or `--threads N`, `NW_DETECT_THREADS`, where it is 0) sets how
many threads work on one picture: tract's matrix
products on the CPU, or ONNX Runtime's CPU operators. The default is one thread on the CPU (as
before; each camera has its own) and ONNX Runtime's own choice. The built-in model is small and gains
little: on an 8-thread laptop busy with other work two threads took about a sixth off a picture's time
and four or eight nothing. A larger model gains more: a YOLOX-M of 640×640 took about 1.9 s a
picture with four threads there instead of 3.5 s with one. Try `nw-detect --check --threads N`.

**A model that takes seconds for one picture** still works: drawings stay until the next result,
objects are followed over the longer gaps, and each analysed picture is a recent one. But an object
needs two sightings to count, so a car seen on one picture only starts no event unless you set
**One sighting is enough at** (for example 85%), and in a watched area **Pictures in a row** should
be 1 or 2. A car that crosses between two pictures is not seen at all: choose a smaller model, more
threads or a graphics card for those.
`nw-detect --check --device cuda` loads the model where it would run, and prints the device, the
time per picture and, if it fell back, why. Builds without the default `onnxruntime` feature
(`cargo build --no-default-features`) run on the CPU only.

**Accuracy.** A small model trained on everyday photos: good on people and vehicles at normal
CCTV distances in daylight, weaker on small, distant or night-time objects. Raise the confidence
or use zones where it reports things that are not there.

### When it runs

Each camera's settings have **When it runs**: *Always* (the default), or *Only at chosen times*.
For chosen times, drag over a week of days and hours, as in the camera's recording schedule: blue
is when the plugin runs, the rest is paused. For example, paint 18:00 to 08:00 on weekdays and the
whole of Saturday and Sunday. Paint in steps of an hour or 15 minutes, or open **Exact Times** to
set days, a start and an end to the minute; an end earlier than the start is on the next morning.
With nothing painted the plugin always runs. NeuroWatch 0.3.0 or newer shows this setting.

Times follow the clock of the computer the plugin runs on, daylight saving included. That matters
when the plugin runs on another computer than NeuroWatch, or NeuroWatch is set to another time zone.

Outside its times a camera's video is neither decoded nor analysed: an open event ends, and there
are no new events, alerts or drawings. NeuroWatch goes on recording; a camera that keeps only
events keeps all its video meanwhile, unless something else detects events on it. The plugin's
status is then `settling` (paused), with the detail "Paused until 22:00". Without shared pictures, analysis
starts again at the camera's first keyframe after the start time.

## Develop

`nw-analytics-protocol` and `nw-analytics-sdk` are included library snapshots with explicit
dependencies; see [`vendor/README.md`](vendor/README.md) for their origin and update procedure.
`src/detector.rs` loads the model and turns pictures into detections, `activity.rs` turns
detections into events, `classes.rs` the model's class file, `drawing.rs` the boxes, `worker.rs` owns decoding and shared
pictures, `server.rs` the authenticated protocol. This repository started as a copy of
[NeuroWatch Motion](https://github.com/ttheekw/Neurowatch-Motion), whose transport, decoding and
packaging it shares.

```sh
cargo fmt --all -- --check
env -u GIO_MODULE_DIR cargo test --workspace --locked
cargo clippy --all-targets --locked -- -D warnings
python3 -m unittest discover -s tests -p 'test_*.py' -v
# A real picture through the whole daemon (any photo with a person in it):
NW_DETECT_TEST_PICTURE=/path/to/person.jpg cargo test --test daemon a_person
# The detector on one picture:
cargo run --release --example detect_image -- /path/to/picture.jpg
```

## Releasing

1. Set the new version in `Cargo.toml` and run `cargo build` (updates `Cargo.lock`).
2. Pin `neurowatch.ref` to a public NeuroWatch commit containing the GStreamer build
   (`scripts/build_release_gstreamer.sh`) and, for the signature check below, the release
   verifier (`crates/nw-release-verify`). Analytics libraries come from this repo's `vendor/`.
3. Push, wait for CI, then tag: `git tag v0.2.0 && git push origin v0.2.0`.

Pushing `main` or opening a pull request runs source checks and tests. Downloadable executables,
installers and Linux packages are built and published **only when a version tag is pushed**
(for example, `v0.2.0`). Normal branch pushes do not produce downloadable packages.

To try the packaging without releasing, run the workflow by hand: **Actions → Release → Run
workflow**, choose the branch and, if you like, enter a version such as `v0.2.0-rc.1` (left
empty, it is the one in `Cargo.toml`). It builds and checks every package exactly as a tag
does and publishes nothing: the packages stay on the run's page as artifacts.

The [Release workflow](.github/workflows/release.yml) builds the Windows installer/ZIP and Linux
packages (x86_64 and arm64), installs each one in clean Ubuntu, Debian, Fedora and Arch
containers, runs `--check`, serves with an access code, and only then publishes the GitHub
Release with a signed `SHA256SUMS` ([Check a download](#check-a-download)) and the version-free
names the download table links to. Before publishing, it checks that signature with NeuroWatch's
own verifier (`crates/nw-release-verify` at the commit in `neurowatch.ref`), the check one-click
setup makes, so a change in cosign or its bundle format stops the release instead of users'
installs. If `neurowatch.ref` is moved to a NeuroWatch commit without that crate (an older
one), the check is skipped with a notice on the run's page. It is skipped the same way for a
pre-release: one-click setup installs only stable releases, so the verifier accepts only
`vMAJOR.MINOR.PATCH` tags. A manual run signs nothing, so
it doesn't make this check. A tag with a suffix (`v0.2.0-rc.1`) is published as a
pre-release. The containers are pulled by digest (the `digest` beside each image in the
workflow): refresh a tag and its digest together. The pinned NeuroWatch revision is public;
no cross-repository token is required.

The [Windows workflow](.github/workflows/windows.yml) is called only by the release workflow
(a tag or a manual run). It checks installer startup at the default local pipe, the sign-in shortcut, identity preservation
on upgrade, and shutdown/shortcut removal on uninstall. Linux native packages include the
automatically enabled user service; package smoke tests also check the default local socket.

Locally: `scripts/package_linux.sh --version v0.2.0 --arch x86_64 --format portable,deb`
(builds NeuroWatch's GStreamer once into `build/gstreamer-sdk`; use a sibling checkout at the
commit in `neurowatch.ref`, or set `NEUROWATCH_DIR`), and on Windows, from an MSVC
developer shell with GStreamer's MSVC packages and Inno Setup 6,
`scripts/package_windows.ps1 -Version v0.2.0` (use `-InnoSetupCompiler` for a custom compiler path).
