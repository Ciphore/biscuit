"""Project Biscuit v5 ("GIGABRAIN") — Strong-to-Weak Qwen3.5-9B Distillation.

Distills sliced ``Qwen/Qwen3.5-9B`` (exact byte-identical 248,320-token vocab
sliced to ``v4``'s 32,768 ``keep_ids``, ~14.5 GiB BF16 on A100-80GB) into
``Qwen3.5-532M`` (``W4A5`` + native ``MTP-1``, exact ``299.31 MiB`` BSCT v4).
"""
