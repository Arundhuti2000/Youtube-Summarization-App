from haystack.nodes import PromptModelInvocationLayer
from haystack.nodes.prompt.invocation_layer import DefaultTokenStreamingHandler
from llama_cpp import Llama
import os
from typing import Dict, List, Union, Type, Optional
import logging

logger = logging.getLogger(__name__)

class LlamaCPPInvocationLayer(PromptModelInvocationLayer):
    def __init__(self, model_name_or_path: Union[str, os.PathLike],
                 max_length: Optional[int] = 128,
                 max_context: Optional[int] = 32000,
                 n_parts: Optional[int] = -1,
                 seed: Optional[int] = 1337,
                 f16_kv: Optional[bool] = True,
                 logits_all: Optional[bool] = False,
                 vocab_only: Optional[bool] = False,
                 use_mmap: Optional[bool] = True,
                 use_mlock: Optional[bool] = False,
                 embedding: Optional[bool] = False,
                 n_threads: Optional[int] = None,
                 n_batch: Optional[int] = 512,
                 last_n_tokens_size: Optional[int] = 64,
                 lora_base: Optional[str] = None,
                 lora_path: Optional[str] = None,
                 verbose: Optional[bool] = True,
                 **kwargs):
        """
        Creates a new Llama CPP InvocationLayer instance.

        :param model_name_or_path: The name or path of the underlying model.
        :param max_length: The maximum number of tokens to generate.
        :param max_context: Maximum context size.
        :param n_parts: Number of parts to split the model into. If -1, the number of parts is automatically determined.
        :param seed: Random seed. -1 for random.
        :param f16_kv: Use half-precision for key/value cache.
        :param logits_all: Return logits for all tokens, not just the last token.
        :param vocab_only: Only load the vocabulary, no weights.
        :param use_mmap: Use mmap if possible.
        :param use_mlock: Force system to keep model in RAM.
        :param embedding: Embedding mode only.
        :param n_threads: Number of threads to use. If None, the number of threads is automatically determined.
        :param n_batch: Maximum number of prompt tokens to batch together when prompting the model.
        :param last_n_tokens_size: Maximum number of tokens to keep in the last_n_tokens deque.
        :param lora_base: Path to base model for LoRA.
        :param lora_path: Path to LoRA file.
        :param verbose: Print verbose output to stderr.
        """
        super().__init__(model_name_or_path)
        self.max_context = max_context
        self.max_length = max_length
        
        # Initialize the Llama model
        self.model = Llama(
            model_path=str(model_name_or_path),
            n_ctx=max_context,
            n_parts=n_parts,
            seed=seed,
            f16_kv=f16_kv,
            logits_all=logits_all,
            vocab_only=vocab_only,
            use_mmap=use_mmap,
            use_mlock=use_mlock,
            embedding=embedding,
            n_threads=n_threads,
            n_batch=n_batch,
            last_n_tokens_size=last_n_tokens_size,
            lora_base=lora_base,
            lora_path=lora_path,
            verbose=verbose
        )

    def invoke(self, *args, **kwargs):
        """
        Invoke the model with the given arguments.
        
        :param args: Positional arguments to pass to the model.
        :param kwargs: Keyword arguments to pass to the model.
        :return: The model output as a list of strings.
        """
        prompt = kwargs.get("prompt", "")
        max_tokens = kwargs.get("max_tokens", self.max_length)
        temperature = kwargs.get("temperature", 0.7)
        top_p = kwargs.get("top_p", 0.95)
        top_k = kwargs.get("top_k", 40)
        repeat_penalty = kwargs.get("repeat_penalty", 1.1)
        stream = kwargs.get("stream", False)
        stop = kwargs.get("stop", [])

        if stream:
            output_stream = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                stop=stop,
                stream=True
            )
            
            # Collect the streamed output
            full_output = ""
            for output in output_stream:
                chunk = output["choices"][0]["text"]
                full_output += chunk
            
            return [full_output]
        else:
            output = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                stop=stop
            )
            
            return [output["choices"][0]["text"]]

    def _ensure_token_limit(self, prompt: str) -> str:
        """
        Ensure that the prompt length is within the model's token limit.
        
        :param prompt: The input prompt.
        :return: The possibly truncated prompt.
        """
        # Tokenize the prompt
        tokens = self.model.tokenize(prompt.encode('utf-8'))
        
        # If the prompt is too long, truncate it
        if len(tokens) > self.max_context - self.max_length:
            tokens = tokens[-(self.max_context - self.max_length):]
            prompt = self.model.detokenize(tokens).decode('utf-8', errors='ignore')
        
        return prompt

    @classmethod
    def supports(cls, model_name_or_path: str, **kwargs) -> bool:
        """
        Check if the given model is supported by this invocation layer.
        
        :param model_name_or_path: The name or path of the model.
        :return: True if the model is supported, False otherwise.
        """
        # Check if the path exists and is a .gguf or .bin file
        if os.path.isfile(model_name_or_path):
            return model_name_or_path.endswith(('.gguf', '.bin'))
        return False
