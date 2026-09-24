"""Independent, frozen, noisy expert references; never ground-truth labels."""

PROTOCOL = 'multi-expert-reference-v1'
MODELS = ('qwen3.8-max-0902', 'deepseek-v4-pro-0813', 'kimi-k2.6')
GENERATION = dict(n=1, temperature=0.6, max_tokens=4096, enable_thinking=False)
ENDPOINT = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions'
