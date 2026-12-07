"""Ask a trained (or base) Inkling model for a move on a FEN.

    python -m llm_rl.play --sampler-path tinker://.../sampler_weights/rl-0300 --fen "<FEN>"

Without --sampler-path it asks the untrained base model. Needs TINKER_API_KEY
in the environment. Prints the reply, the parsed move, and whether it is legal.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

import chess

from llm_rl.prompts import parse_model_move, user_prompt
from llm_rl.records import RenderedPrompt
from llm_rl.tinker_client import TinkerSampler, require_api_key, tokens_of_model_input


async def ask(fen: str, sampler_path: str | None, model: str, temperature: float) -> dict:
    require_api_key()
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    service = tinker.ServiceClient()
    if sampler_path:
        client = await service.create_sampling_client_async(model_path=sampler_path)
    else:
        client = await service.create_sampling_client_async(base_model=model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(model), get_tokenizer(model))
    board = chess.Board(fen)
    text = user_prompt(board)
    model_input = renderer.build_generation_prompt([{"role": "user", "content": text}], effort=0.0)
    prompt = RenderedPrompt(text=text, token_ids=tokens_of_model_input(model_input), model_input=model_input)
    comp = (await TinkerSampler(client, renderer, tinker, newline_stop=False).sample(prompt, 1, 1024, temperature))[0]
    parsed = parse_model_move(board, comp.text)
    out = {"fen": board.fen(), "reply": comp.text, "move": parsed.uci, "status": parsed.status}
    if parsed.status == "legal" and parsed.uci:
        out["san"] = board.san(chess.Move.from_uci(parsed.uci))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m llm_rl.play")
    parser.add_argument("--fen", required=True)
    parser.add_argument("--sampler-path", default=None)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Small")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args(argv)
    print(json.dumps(asyncio.run(ask(args.fen, args.sampler_path, args.model, args.temperature)), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
