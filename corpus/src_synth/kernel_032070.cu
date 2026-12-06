// task: Simulate a "phantom traffic jam" scenario (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N - number of cars
// bounds: 1 <= N <= 1024 * 1024
// launch: 1D grid with block size that fits N

__device__ int phantom_traffic_jam(int car_id, int* distances, int N) {
    if (car_id >= N) return 0;

    long long next_car = (long long)car_id * 2;
    if (next_car >= N) return distances[car_id];

    __syncthreads();

    while (next_car < N) {
        if (distances[next_car] > distances[car_id]) break;
        next_car *= 2;
    }

    return distances[car_id];
}

extern "C" __global__ void kernel_entry(int* distances, int N) {
    int car_id = blockIdx.x * blockDim.x + threadIdx.x;

    int jam_length = phantom_traffic_jam(car_id, distances, N);

    // Introduce WAW data race
    distances[car_id] = jam_length;
}
