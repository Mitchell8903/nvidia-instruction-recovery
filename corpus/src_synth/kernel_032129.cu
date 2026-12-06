// task: TSP 3-opt swap evaluation (float, current route segments, out-of-place).
// injection_type: oob_read

// args:   float *distances - distance matrix, int *route - current route, float *out_of_place - out-of-place evaluation
// bounds: distances is square with side N, route has length N+1, out_of_place has length 3N-6
// launch: gridDim.x * blockDim.x >= N*(N-1)*(N-2)/6

extern "C" __global__ void kernel_entry(float *distances, int *route, float *out_of_place) {
    const int n = gridDim.x * blockDim.x;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        const int j = route[i % n];
        const int k = route[(i / n + 1) % n];
        const int l = route[(i / n + 2) % n];

        float delta = distances[j * n + k] + distances[k * n + l] - distances[j * n + l]; // oob read here
        out_of_place[i] = delta;
    }
}
