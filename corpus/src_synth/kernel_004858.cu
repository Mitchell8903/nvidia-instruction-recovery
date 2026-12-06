// task: Binary search `int` array for equal range (lower and upper bounds)
// injection_type: divergent_thread

// args:   arr: input int array, size: number of elements in the array, target: value to search for
// bounds: arr is a valid pointer to at least size integers, size > 0
// launch: grid-stride loop, equal number of threads per block

extern "C" __global__ void kernel_entry(int* arr, int size, int target) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;

    int lower = -1, upper = size;
    while (lower + 1 < upper) {
        int mid = lower + (upper - lower) / 2;
        if (arr[mid] == target) {
            lower = mid;
            upper = mid;
            break;
        } else if (arr[mid] < target) {
            lower = mid;
        } else {
            upper = mid;
        }
    }

    // Mark the range
    if (lower != -1 && upper != size) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        arr[lower] = -1;  // mark lower bound
        arr[upper] = 1;   // mark upper bound
    }
}
