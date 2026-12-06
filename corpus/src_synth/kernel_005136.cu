// task: Search `int` array for values that are perfect numbers
// injection_type: war_data_race

// args:   int *arr - input array, int n - number of elements in arr
// bounds: n > 0
// launch: 1 block with grid size equal to ceil(n / blockDim.x)

extern "C" __global__ void kernel_entry(int *arr, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    int sum = 0;
    for (int i = 1; i <= idx / 2; ++i) {
        if (idx % i == 0) {
            sum += i;
        }
    }

    __shared__ bool is_perfect[32];
    is_perfect[threadIdx.x] = (sum == idx);
    // Removed __syncthreads()

    int perfect_count = 0;
    for (int i = 0; i < 32; ++i) {
        if (is_perfect[i]) {
            atomicAdd(&perfect_count, 1);
        }
    }

    arr[idx] = perfect_count;
}
