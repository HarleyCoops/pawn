#!/usr/bin/env python3
"""Plan a single Prime Intellect GPU pod for the Pawn reproduction.

`print` only writes commands. It does not call the API.

`create` runs `prime pods create`, which rents a GPU and spends money.
It refuses to run unless you pass --i-understand-this-bills.
Nothing in this repository's tests or CI calls `create`.

Command names follow the Prime CLI docs:
https://docs.primeintellect.ai/cli-reference/introduction
https://docs.primeintellect.ai/cli-reference/check-gpu-availability
https://docs.primeintellect.ai/cli-reference/provision-gpu
"""

import argparse
import shutil
import subprocess
import sys

DEFAULT_IMAGE = "ubuntu_22_cuda_12"
DEFAULT_NAME = "pawn-train"


def valid_name(name: str) -> bool:
    return bool(name) and any(ch.isalpha() for ch in name) and all(ch.isalnum() or ch == "-" for ch in name)


def availability_command() -> list[str]:
    return ["prime", "availability", "list", "--gpu-count", "1"]


def interactive_create_command(offer_id: str, name: str, image: str) -> list[str]:
    """The create command the docs show, without --yes, so the CLI asks you to confirm.

    The offer id already selects the GPU count. Passing --gpu-count as well is
    unnecessary: the CLI sets the count from the offer.
    Disk, vCPU, and memory are left off on purpose so the CLI prompts with
    that offer's min, max, and default. --yes does not skip those prompts.
    """
    return [
        "prime",
        "pods",
        "create",
        "--id",
        offer_id,
        "--name",
        name,
        "--image",
        image,
    ]


def noninteractive_create_command(
    offer_id: str,
    name: str,
    image: str,
    disk_size: int,
    vcpus: int,
    memory: int,
) -> list[str]:
    """A create command that does not prompt.

    --yes only skips the final confirmation. Disk, vCPU, and memory still
    prompt when they are omitted and the offer has a range, so they are
    required here. Confirm the numbers against `prime availability list`
    before you run this. Lowering vCPUs below the offer default can still
    add cost; the provision API guide says so.
    """
    return [
        "prime",
        "pods",
        "create",
        "--id",
        offer_id,
        "--name",
        name,
        "--image",
        image,
        "--disk-size",
        str(disk_size),
        "--vcpus",
        str(vcpus),
        "--memory",
        str(memory),
        "--yes",
    ]


def print_plan(offer_id: str, name: str, image: str) -> str:
    create = " ".join(interactive_create_command(offer_id, name, image))
    avail = " ".join(availability_command())
    return f"""These commands do not run until you copy them.
Creating a pod bills your Prime Intellect account until you terminate it.

Look at one-GPU offers and copy an ID from the ID column:
{avail}

Create one pod. You will be asked to confirm. The image name below is the
example from the provision guide. If the offer rejects it, run the same
command without --image and read the image menu the CLI prints.
{create}

Wait until the status says ACTIVE, then SSH in:
prime pods status POD_ID
prime pods ssh POD_ID

When the run is copied off the pod, terminate it so billing stops:
prime pods terminate POD_ID

Do not pass --env on create if you want the ubuntu_22_cuda_12 image.
The CLI drops that image, and Runpod offers, when --env is set.
"""


def _check_common(name: str, image: str) -> str | None:
    if not valid_name(name):
        return "Pod names must use letters, numbers, and dashes, and contain a letter."
    if not image:
        return "An image name is required. ubuntu_22_cuda_12 is the provision guide's example."
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan or create one Prime Intellect GPU pod for Pawn.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    printed = sub.add_parser("print", help="print commands, do not call the API")
    printed.add_argument("--id", required=True, help="short ID from prime availability list")
    printed.add_argument("--name", default=DEFAULT_NAME)
    printed.add_argument("--image", default=DEFAULT_IMAGE)

    created = sub.add_parser("create", help="rent a pod; spends money")
    created.add_argument("--id", required=True)
    created.add_argument("--name", default=DEFAULT_NAME)
    created.add_argument("--image", default=DEFAULT_IMAGE)
    created.add_argument("--disk-size", type=int, required=True)
    created.add_argument("--vcpus", type=int, required=True)
    created.add_argument("--memory", type=int, required=True)
    created.add_argument(
        "--i-understand-this-bills",
        action="store_true",
        help="required. prime pods create rents a GPU and charges the account",
    )

    args = parser.parse_args(argv)
    problem = _check_common(args.name, args.image)
    if problem:
        print(problem, file=sys.stderr)
        return 2

    if args.cmd == "print":
        print(print_plan(args.id, args.name, args.image), end="")
        return 0

    if args.cmd != "create":
        print(f"unknown command {args.cmd}", file=sys.stderr)
        return 2

    if not args.i_understand_this_bills:
        print(
            "Refusing to create a pod. That call spends money.\n"
            "Re-read docs/RUN_ON_PRIME_INTELLECT.md. If you still want to rent the GPU, "
            "pass --i-understand-this-bills.\n",
            file=sys.stderr,
        )
        print(" ".join(interactive_create_command(args.id, args.name, args.image)))
        return 2

    if shutil.which("prime") is None:
        print(
            "The prime command is not installed.\n"
            "The CLI introduction installs it with: uv tool install prime\n"
            "https://docs.primeintellect.ai/cli-reference/introduction",
            file=sys.stderr,
        )
        return 127

    command = noninteractive_create_command(
        args.id, args.name, args.image, args.disk_size, args.vcpus, args.memory
    )
    print("Running:", " ".join(command), flush=True)
    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
