import onnxruntime as ort

from loader.load_core import LoadCore
from processing.processing_core import ProcessingCore, EmptyProcessing


class LoadONNX(LoadCore):

    default_input_layout = "NCHW"
    expects_batch_dim = True

    def __init__(
        self,
        config_path: str = "config.json",
        processing: ProcessingCore | None = None,
    ) -> None:
        super().__init__(config_path=config_path, processing=processing)
        self._model_path = self.config["model_path"]

    def _load_model(self):
        self.model = ort.InferenceSession(
            self._model_path
        )

    def _load_io_details(self):
        self.input_details = {
            meta.name: meta.shape
            for meta in self.model.get_inputs()
        }
        self.output_details = {
            meta.name: meta.shape
            for meta in self.model.get_outputs()
        }

    def _infer(self, x):
        input_names = list(self.input_details.keys())
        inpt_dict = {}
        if len(input_names) == 1:
            inpt_dict[input_names[0]] = x
        else:
            for name, value in zip(input_names, x):
                inpt_dict[name] = value
        return self.model.run(None, inpt_dict)

    def _release_resources(self) -> None:
        pass
