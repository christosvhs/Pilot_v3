import threading

from retriever import Retriever, RETRIEVER_SPECS
from generator import Generator, AVAILABLE_MODELS

DEFAULT_RETRIEVER = "bge"


class RAGPipeline:
    def __init__(
        self,
        n_results: int = 20,
        default_llm: str = "krikri",
        load_in_4bit: bool = False,  # kept for call-site compatibility; unused (LLM is remote)
    ):
        self.n_results = n_results
        # Only the default retriever loads at startup. The others (hidden in the UI) load on
        # first use, so their models and indexes are not downloaded unless needed.
        self.retrievers = {DEFAULT_RETRIEVER: Retriever(DEFAULT_RETRIEVER, n_results=n_results)}
        self.current_llm = default_llm
        self.generator = Generator(model_name=AVAILABLE_MODELS[default_llm])
        self._lock = threading.Lock()

    def _get_retriever(self, retriever_type: str) -> Retriever:
        if retriever_type not in RETRIEVER_SPECS:
            retriever_type = DEFAULT_RETRIEVER
        if retriever_type not in self.retrievers:
            print(f"\n[PIPELINE] Loading retriever: {retriever_type}")
            self.retrievers[retriever_type] = Retriever(retriever_type, n_results=self.n_results)
        return self.retrievers[retriever_type]

    def _switch_llm_unlocked(self, llm_type: str):
        # The LLM runs remotely, so "switching" just changes which model name we request.
        if llm_type == self.current_llm or llm_type not in AVAILABLE_MODELS:
            return
        print(f"\n[PIPELINE] Switching LLM: {self.current_llm} -> {llm_type}")
        self.generator.model_name = AVAILABLE_MODELS[llm_type]
        self.current_llm = llm_type

    def switch_llm(self, llm_type: str):
        with self._lock:
            self._switch_llm_unlocked(llm_type)

    def run(
        self,
        dialog_history: list[str],
        retriever_type: str = DEFAULT_RETRIEVER,
        llm_type: str = "krikri",
        temperature: float = None,
        top_p: float = None,
        max_tokens: int = None,
    ) -> dict:
        with self._lock:
            self._switch_llm_unlocked(llm_type)
            retriever = self._get_retriever(retriever_type)
            user_query = dialog_history[-1]
            retrieved = retriever.retrieve(dialog_history)
            response = self.generator.generate(
                dialog_history,
                retrieved,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_tokens,
            )
            return {
                "query": user_query,
                "retrieved_documents": retrieved,
                "response": response,
            }
