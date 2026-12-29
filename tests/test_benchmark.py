def test_benchmark_calculation():
    inference_times = [80.0, 82.0, 84.0]

    average_time = sum(inference_times) / len(inference_times)
    estimated_fps = 1000 / average_time

    assert round(average_time, 2) == 82.00
    assert round(estimated_fps, 2) == 12.20


def test_benchmark_values_are_positive():
    inference_times = [80.0, 82.0, 84.0]

    assert all(value > 0 for value in inference_times)