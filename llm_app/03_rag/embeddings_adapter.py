"""ragas 旧接口（BaseRagasEmbeddings）的本地 BGE 适配器。

为什么需要它：ResponseRelevancy 内部调用 embed_query / embed_documents，
而 ragas 0.4.4 自带的 HuggingFaceEmbeddings 是新接口（只有 embed_text），
两者不兼容；继承 HuggingfaceEmbeddings 又会因缺异步方法而无法实例化。
"""
import config

from ragas.embeddings.base import BaseRagasEmbeddings
from sentence_transformers import SentenceTransformer


class LocalBgeEmbeddings(BaseRagasEmbeddings):
    """把 sentence-transformers 的 BGE 模型包成 ragas 旧接口。"""

    def __init__(self, model_name: str, normalize: bool = True):
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, local_files_only=True)
        self.normalize = normalize

    # ---- 同步接口 ----
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._model.encode(
            list(texts), normalize_embeddings=self.normalize
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode(
            [text], normalize_embeddings=self.normalize
        )[0].tolist()

    # ---- 异步接口（ragas 的抽象方法要求，直接复用同步实现）----
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)