"""M1: inverse-cai 0.4.8 unchanged except (1) the proposer prompt's instruction is replaced by
methods/prompts.py:M1_PROPOSER_NEW_INSTRUCTION and (2) clustering embeddings go through OpenRouter."""
import os, sys, importlib.util
H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mp", f"{H}/../methods/prompts.py"); MP = importlib.util.module_from_spec(spec); spec.loader.exec_module(MP)
import inverse_cai.experiment.config.prompts as P
assert MP.M1_PROPOSER_OLD_INSTRUCTION in P.DEFAULT_GENERATOR_PROMPT_V2
P.DEFAULT_GENERATOR_PROMPT_V2 = P.DEFAULT_GENERATOR_PROMPT_V2.replace(MP.M1_PROPOSER_OLD_INSTRUCTION, getattr(MP, os.environ.get('M1_INSTR', 'M1_PROPOSER_NEW_INSTRUCTION')))
from langchain_openai import OpenAIEmbeddings
import inverse_cai.models
inverse_cai.models.get_embeddings_model = lambda name: OpenAIEmbeddings(
    model="openai/text-embedding-3-small", base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"], check_embedding_ctx_length=False)
from inverse_cai.experiment.core import run
run()
