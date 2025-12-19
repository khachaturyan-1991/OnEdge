from typing import Any

from loader.load_core import LoadCore
from processing.processin_core import ProcessingCore, EmptyProcessing


class DummyBackend(LoadCore):
    """
    Dummy backend for validating lifecycle and API correctness.
    """
    def __init__(
        self,
        config_path: str = "config.json",
        processing: ProcessingCore | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._factor: float | None = None

    def _load_model(self) -> None:
        self.model = lambda x: self.config.get("factor", 1.0) * x

    def _load_io_details(self) -> None:
        self.input_shape = "any"
        self.output_shape = "any"

    def _infer(self, x: Any) -> Any:
        assert self.model is not None
        return self.model(x)

    def _release_resources(self) -> None:
        self._factor = None


if __name__ == "__main__":

    model = DummyBackend("./tests/dummy_config.json", processing=None)
    model.load()
    y = model.run(10)
    model.close()
    
    print(y)
