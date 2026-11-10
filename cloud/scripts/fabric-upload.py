"""Push the Gridiron bundle from the template's workspace onto the FABRIC slice.

Run inside the course notebook (csc478/00_rke2_ssh/rke2.ipynb), in a new cell AFTER the
RKE2 cell has succeeded, so the notebook's own `slice` object is reused:

    %run -i /home/fabric/workspace/fabric-upload.py

`-i` runs this file in the notebook's namespace; without it there is no `slice`. It
uploads nothing secret: the API key is generated on node1 by deploy.sh, and the FABRIC
token and SSH keys stay where the template keeps them.
"""

WORKSPACE = "/home/fabric/workspace"
IMAGES = "gridiron-images-amd64.tar"
DEPLOY = "gridiron-deploy.tar.gz"
IMPORTER = "fabric-import-images.sh"
EXPECTED_IMAGES = 4

try:
    slice  # noqa: B018, F821 - provided by the notebook via `%run -i`
except NameError:
    raise SystemExit("no `slice` in scope: run the notebook's slice/RKE2 cells first, "
                     "then `%run -i` this file (the -i matters)") from None

node1 = slice.get_node("node1")  # noqa: F821
node1.upload_file(f"{WORKSPACE}/{DEPLOY}", DEPLOY)
node1.execute(f"rm -rf gridiron && mkdir -p gridiron && tar -C gridiron -xzf {DEPLOY}")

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

if short:
    raise SystemExit(f"image import incomplete on: {', '.join(short)} - do not deploy yet")
print("\nAll nodes have the images. Next, on node1:\n"
      "  cd gridiron && scripts/deploy.sh fabric\n"
      "  export GRIDIRON_URL=http://192.168.1.1:30080 && scripts/demo.sh")
