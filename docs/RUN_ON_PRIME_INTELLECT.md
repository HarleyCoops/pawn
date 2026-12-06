# Run Pawn on a Prime Intellect GPU pod

This is a rented Linux machine with one NVIDIA GPU, billed by the hour. It is Prime Intellect's on-demand compute, not Hosted Training and not prime-rl.

Pawn is a custom 0.94-million-parameter model. The weights are a small safetensors file in this repository, not a Hugging Face language model. Hosted Training and prime-rl are for that other kind of training. Do not dispatch this run through them.

- Hosted Training overview: <https://docs.primeintellect.ai/hosted-training/getting-started>
- prime-rl overview: <https://docs.primeintellect.ai/prime-rl/overview>
- On-demand pods, CLI overview: <https://docs.primeintellect.ai/cli-reference/introduction>
- Availability: <https://docs.primeintellect.ai/cli-reference/check-gpu-availability>
- Create a pod: <https://docs.primeintellect.ai/cli-reference/provision-gpu>
- Disks: <https://docs.primeintellect.ai/cli-reference/managing-disks>
- CLI configuration: <https://docs.primeintellect.ai/cli-reference/config-cli>
- Create-pod API, including the example image name `ubuntu_22_cuda_12`: <https://docs.primeintellect.ai/api-reference/provision-gpu>
- Pod status, the `sshConnection` field, and delete: <https://docs.primeintellect.ai/api-reference/managing-pods>

Nothing in this repository creates a pod for you. `scripts/prime_pod.py print` only prints commands. `scripts/prime_pod.py create` will call `prime pods create`, and it refuses unless you pass `--i-understand-this-bills`. That flag was not used while writing this page. No pod was created, and no availability request was sent.

The CLI notes below were checked against the docs pages above and against the CLI source on the `main` branch of <https://github.com/PrimeIntellect-ai/prime> (`packages/prime/src/prime_cli/commands/pods.py`) on 6 December 2026. Two details are in that source and not on the provision doc page that was fetched: `--yes` / `-y` skips only the final "Do you want to create this pod?" question, and passing `--env` makes the CLI drop the `ubuntu_22_cuda_12` image and drop Runpod offers. Do not pass `--env` if you want that image.

## What you are renting

One GPU. Filter the catalog with `--gpu-count 1`. A 1-million-parameter model does not need an H100. The availability table shows the hourly price. Prices move, so read the table instead of trusting a number from this page.

The pod's `--image` value is a name from that offer's image list, not a Docker Hub address. The provision API guide's example is `ubuntu_22_cuda_12`. When `--image` is omitted, the CLI prints the names that offer actually has and asks you to pick one. If a create call rejects `ubuntu_22_cuda_12`, run create again without `--image` and use a name from that menu.

This repository's `Dockerfile.cuda` is for your own machine (`docs/SETUP_LINUX_PC.md`). On the pod, the reliable path is `uv` on the Prime image: clone the repo and let uv install the libraries. If the pod also has Docker and you have pushed `pawn-cuda` to a registry you can pull from, you can run that image instead. The Prime `--image` flag will not pull an arbitrary registry image. That distinction is the difference between Prime's image name and Docker's image name.

## Disk, RAM, and time

Use the measured and estimated figures in `docs/SETUP_LINUX_PC.md`. Short version:

- The small prep that was measured wrote 98,565,378 bytes and peaked around 276 MB of process memory. A pod's default disk is enough for that. The 22.6 GB compressed dump is not stored if you use `--url`.
- The full 180,000,000-row prep is estimated at about 15.9 GB of shards and about 23 minutes on a machine like the 4-CPU box that was measured. Give the pod at least 80 GB of disk for the full run so the operating system and the shards both fit. That 80 GB figure is an estimate, not a measurement from a pod.
- Training loads the rows into system RAM. The full set is estimated at 20 GB or more of RAM. A small 1,000,000-row run is estimated under 2 GB. GPU memory of 8 GB is estimated to be enough. None of the training figures were measured, and no pod was started.

When the CLI prompts for disk size, vCPUs, and memory, the prompt shows that offer's minimum, maximum, and default. The provision API guide says that changing vCPUs, including lowering them below the default, can add to the hourly price. Accept the defaults unless you have a reason not to. `--yes` does not answer those prompts. It only skips the last confirmation. To run create without any prompt you must pass `--disk-size`, `--vcpus`, and `--memory` yourself, after you have read the offer.

## 1. Install the CLI and log in

Install uv if you do not have it. The installer is documented at <https://docs.astral.sh/uv/getting-started/installation/>.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
source "$HOME/.local/bin/env"
```

The CLI overview installs the Prime command with uv.

```bash
uv tool install prime
```

Log in. This opens a browser or asks for an API key. The key needs permission to read and write instances. The provision page says that.

```bash
prime login
```

An SSH key is how you log into the pod. The config page's default path is `~/.ssh/id_rsa`. You can generate a key in the Prime dashboard under your profile, which the CLI overview links from `app.primeintellect.ai`. Point the CLI at the private key file.

```bash
prime config set-ssh-key-path
```

The CLI overview says to run `chmod 400` on that private key before SSH.

```bash
chmod 400 ~/.ssh/id_rsa
```

Use your real key path if it is not `id_rsa`.

Check the configuration. The API key is shown masked.

```bash
prime config view
```

## 2. See one-GPU offers

This lists offers. It does not rent anything. The availability page documents `--gpu-count`.

```bash
prime availability list --gpu-count 1
```

Copy the short ID from the ID column of a row whose stock and price you accept. The Disk column is the default disk in GB. For the full training set, plan on raising that to at least 80 GB when the later prompt allows it. For `--small`, the default is enough.

You can print the rest of the commands, with your ID filled in, without calling the API.

```bash
python scripts/prime_pod.py print --id YOUR_OFFER_ID
```

## 3. Create one pod

This is the step that starts billing. Read the summary the CLI prints, then answer the confirmation.

```bash
prime pods create --id YOUR_OFFER_ID --name pawn-train --image ubuntu_22_cuda_12
```

The CLI then asks for disk, vCPUs, and memory when the offer has a range, and asks you to confirm. Pod names may use letters, numbers, and dashes, and must contain a letter. `pawn-train` is valid.

If you omit `--image`, the CLI lists the images on that offer. Pick one that includes CUDA. A PyTorch image, if the menu has one, saves you from installing PyTorch later. `ubuntu_22_cuda_12` is the documented example and does not include this repository.

Do not pass `--env` on that line if you want `ubuntu_22_cuda_12`.

The non-interactive form exists for when you already know the numbers. It spends money immediately because of `--yes`.

```bash
python scripts/prime_pod.py create --id YOUR_OFFER_ID --image ubuntu_22_cuda_12 --disk-size 80 --vcpus 8 --memory 32 --i-understand-this-bills
```

Replace the disk, vCPU, and memory numbers with values inside the range from the offer. The example numbers are not a quote and were not submitted to the API.

## 4. Wait, then SSH in

The create command prints a pod id. Status is documented on the provision page.

```bash
prime pods status POD_ID
```

Wait until the status is ACTIVE. The managing-pods API shows an `sshConnection` string shaped like `root@203.0.113.10 -p 22` (that host is an example of the shape, not a machine that was used). The CLI's SSH command splits that string on ` -p ` to get the host and the port.

```bash
prime pods ssh POD_ID
```

You are now in a shell on the pod. The commands in the next section are typed there, not on your laptop.

## 5. On the pod: tools, code, small prep

`ubuntu_22_cuda_12` is an Ubuntu image with CUDA drivers, not a copy of this repo. Install the packages prep and Stockfish need. `apt-get update` refreshes the package list. The second command installs the programs.

```bash
sudo apt-get update
```

```bash
sudo apt-get install -y stockfish zstd git curl ca-certificates
```

If you are already root, `sudo` is unnecessary. `scripts/on_pod.sh` checks for that.

Install uv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
source "$HOME/.local/bin/env"
```

Clone the repository. After this page's pull request is merged, `main` contains the Linux prep changes. Until then, check out that pull request's branch after cloning.

```bash
git clone https://github.com/HarleyCoops/pawn.git
```

```bash
cd pawn
```

Install the Python libraries into `.venv`.

```bash
uv sync
```

Download the puzzle list into `data/puzzles.csv`.

```bash
mkdir -p data
```

```bash
curl -L -o data/puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
```

Build the 1,000,000-position training set. This streams the dump and stops. It does not write the 22.6 GB compressed file to disk.

```bash
uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

`scripts/on_pod.sh` runs the install, clone-directory prep, and the `--small` command above, from a checkout that already exists. It does not create a pod.

```bash
bash scripts/on_pod.sh
```

## 6. Train, after the PyTorch port

`train.py` in this checkout still imports MLX. On the Linux machine used to test prep, `import mlx.core` failed with `ImportError: libmlx.so: cannot open shared object file`. `scripts/on_pod.sh` looks for `import mlx` in `train.py` and, while that line is there, prints the training command and exits without training.

When the port removes those imports, install whatever the updated `pyproject.toml` pins and run the small job. `--positions 1000000` matches `--small`.

```bash
uv sync
```

```bash
uv run train.py --name pawn1m_small --data data/evals --positions 1000000
```

The full data set, only after a full prep and on a pod with enough RAM (see the estimate above):

```bash
uv run prep.py --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

```bash
uv run train.py --name pawn1m_180m --data data/evals --positions 180000000
```

Today's `train.py` writes:

- `checkpoints/pawn1m_small.log.jsonl` (or `pawn1m_180m`, matching `--name`)
- `checkpoints/pawn1m_small_best` when validation loss improves
- `checkpoints/pawn1m_small` at puzzle checks and at the end

If the port changes those paths, trust `train.py` over this list.

The optional Docker path, if `docker` exists on the pod and you have pushed an image built from `Dockerfile.cuda`:

```bash
docker pull YOUR_REGISTRY/pawn-cuda:latest
```

```bash
docker run --rm --gpus all -v "$HOME/pawn:/workspace" -w /workspace YOUR_REGISTRY/pawn-cuda:latest uv run prep.py --small --url https://database.lichess.org/lichess_db_eval.jsonl.zst
```

That image name is yours. Prime's `--image ubuntu_22_cuda_12` does not pull it.

## 7. Copy checkpoints and logs back

Do this before you terminate the pod. The pod's disk goes away with it, unless you attached a persistent disk (next section).

From your laptop, not from the pod, read the connection string.

```bash
prime pods status POD_ID
```

If the string is `root@HOST -p PORT`, the copy command is the following, with `HOST`, `PORT`, and the SSH key path filled in. The remote folder is wherever you cloned. The commands above used `~/pawn`, which is `/root/pawn` if you are root.

```bash
scp -P PORT -i ~/.ssh/id_rsa -r root@HOST:~/pawn/checkpoints ./checkpoints
```

`scp` is a separate program from `prime pods ssh`. The CLI source does not have a `prime pods scp` command. The port flag is `-P` (capital) for `scp`, and `-p` inside the Prime connection string.

## 8. Terminate the pod

This stops the GPU bill. The provision page says the CLI asks you to confirm. The CLI source also accepts `--yes` to skip that question.

```bash
prime pods terminate POD_ID
```

Confirm that it is gone.

```bash
prime pods list
```

## Optional: a persistent disk

Skip this for a single small run if you will `scp` the checkpoints before terminate. A disk keeps billing after the pod is gone, until you terminate the disk too. The disks page says that.

Look at disk offers in the same region as the GPU you want. The availability page documents this command.

```bash
prime availability disks
```

Create one. `--size` is gigabytes. 100 is enough for the full shard estimate plus checkpoints, and it is a choice, not a measurement. This command spends money.

```bash
prime disks create --id DISK_OFFER_ID --size 100 --name pawn-data
```

Attach it at pod creation. The GPU offer has to be in the same location as the disk. The availability command can take `--disks` to filter.

```bash
prime availability list --gpu-count 1 --disks DISK_ID
```

```bash
prime pods create --id GPU_OFFER_ID --disks DISK_ID --name pawn-train --image ubuntu_22_cuda_12
```

The provision API guide says the persistent disk is mounted at `/data` once the pod is up. Copy the checkpoint folder there before you terminate the pod, so it survives.

```bash
cp -a ~/pawn/checkpoints /data/checkpoints
```

When you no longer need the disk, terminate it. The disks page says this is permanent.

```bash
prime disks terminate DISK_ID
```
