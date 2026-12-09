"""Rebuild Gridiron on a FABRIC slice in one notebook cell: upload, import, deploy, verify.

Run inside the course notebook (csc478/00_rke2_ssh/rke2.ipynb), in a new cell AFTER the
RKE2 cell has succeeded, so the notebook's own `slice` object is reused:

    %run -i /home/fabric/workspace/fabric-upload.py

It uploads the bundle to node1, imports the four images on every node, then on node1
runs scripts/deploy.sh fabric and scripts/smoke.sh, and prints how long each phase took.
Set GRIDIRON_DEPLOY = False in the notebook before running it to upload and import only.

`-i` runs this file in the notebook's namespace; without it there is no `slice`. It
uploads nothing secret: the API key is generated on node1 by deploy.sh, and the FABRIC
token and SSH keys stay where the template keeps them.
"""

WORKSPACE = "/home/fabric/workspace"
IMAGES = "gridiron-images-amd64.tar"
DEPLOY = "gridiron-deploy.tar.gz"
IMPORTER = "fabric-import-images.sh"
EXPECTED_IMAGES = 4
DATAPLANE_URL = "http://192.168.1.1:30080"

import time  # noqa: E402

timings = []
_t = time.monotonic()


def phase(name):
    global _t
    now = time.monotonic()
    timings.append((name, now - _t))
    _t = now

try:
    slice  # noqa: B018, F821 - provided by the notebook via `%run -i`
except NameError:
    raise SystemExit("no `slice` in scope: run the notebook's slice/RKE2 cells first, "
                     "then `%run -i` this file (the -i matters)") from None

node1 = slice.get_node("node1")  # noqa: F821
node1.upload_file(f"{WORKSPACE}/{DEPLOY}", DEPLOY)
node1.execute(f"rm -rf gridiron && mkdir -p gridiron && tar -C gridiron -xzf {DEPLOY}")
phase("upload manifests + scripts to node1")

# Every node, not just node1: a Pod may be scheduled on any of them, and with
# imagePullPolicy IfNotPresent a node without the image cannot start it.
short = []
for node in slice.get_nodes():  # noqa: F821
    name = node.get_name()
    print(f"==> {name}: uploading and importing images")
    node.upload_file(f"{WORKSPACE}/{IMAGES}", IMAGES)
    node.upload_file(f"{WORKSPACE}/{IMPORTER}", IMPORTER)
    stdout, _ = node.execute(f"sudo bash {IMPORTER} {IMAGES}", quiet=True)
    found = sum(1 for line in stdout.splitlines() if "gridiron-" in line)
    print(f"    {found}/{EXPECTED_IMAGES} gridiron images present")
    if found < EXPECTED_IMAGES:
        short.append(name)

phase("upload + import images on every node")
if short:
    raise SystemExit(f"image import incomplete on: {', '.join(short)} - do not deploy yet")

if not globals().get("GRIDIRON_DEPLOY", True):
    print("\nAll nodes have the images. Next, on node1:\n"
          "  cd gridiron && scripts/deploy.sh fabric\n"
          f"  export GRIDIRON_URL={DATAPLANE_URL} && scripts/smoke.sh")
    raise SystemExit(0)

print("\n==> node1: scripts/deploy.sh fabric")
node1.execute("cd gridiron && scripts/deploy.sh fabric")
phase("deploy (validate, apply, wait for rollouts)")
print("\n==> node1: scripts/smoke.sh")
out, _ = node1.execute(f"cd gridiron && GRIDIRON_URL={DATAPLANE_URL} scripts/smoke.sh")
phase("smoke test")

print("\nRebuild timings:")
for name, secs in timings:
    print(f"  {secs:6.0f} s  {name}")
print(f"  {sum(s for _, s in timings):6.0f} s  total, after the RKE2 cell")
if "SMOKE: PASS" not in out:
    raise SystemExit("smoke test did not pass - see the FAIL lines above")
print(f"\nRebuilt and verified. On node1: cd gridiron && export GRIDIRON_URL={DATAPLANE_URL}")
