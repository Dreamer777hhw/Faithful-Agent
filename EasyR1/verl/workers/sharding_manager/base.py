# Copyright 2024 Bytedance Ltd. and/or its affiliates

from ...protocol import DataProto


class BaseShardingManager:
    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_value, traceback):
        pass

    def preprocess_data(self, data: DataProto) -> DataProto:
        return data

    def postprocess_data(self, data: DataProto) -> DataProto:
        return data
