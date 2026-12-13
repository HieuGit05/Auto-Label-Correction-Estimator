from alce.detectors.infer import yolo_device_of
from alce.detectors.train import device_count_of


def test_device_count_of_single_and_multiple_gpus():
    assert device_count_of("0") == 1
    assert device_count_of("0,1") == 2
    assert device_count_of("0, 1, 2") == 3


def test_device_count_of_cpu_counts_as_one():
    assert device_count_of("cpu") == 1
    assert device_count_of("") == 1


def test_yolo_device_of_maps_torch_devices_to_ultralytics():
    assert yolo_device_of("cpu") == "cpu"
    assert yolo_device_of("cuda") == "0"
    assert yolo_device_of("cuda:1") == "1"
