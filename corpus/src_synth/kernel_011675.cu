// task: Linear probing find minimum value (int key, int val)
// injection_type: waw_data_race

// args:   <meaning of each argument>
// bounds: <bounds assumptions>
// launch: <launch contract>

extern "C" __global__ void kernel_entry(int* keys, int* vals, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    int min_val = INT_MAX;
    int min_key = 0;
    for (long long i = idx; i < size; i += gridDim.x * blockDim.x) {
        if (vals[i] < min_val || (vals[i] == min_val && keys[i] < min_key)) {
            min_val = vals[i];
            min_key = keys[i];
        }
    }

    __shared__ int shared_min_val[256];
    shared_min_val[threadIdx.x] = min_val;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (shared_min_val[threadIdx.x] > shared_min_val[threadIdx.x + s]) {
                shared_min_val[threadIdx.x] = shared_min_val[threadIdx.x + s];
            }
        }
        __syncthreads();
    }

    // Removed the atomicMin to introduce WAW race
    // min_val = shared_min_val[0];
    // int* out_vals = keys; // Assuming output is written to the same location as keys
    // *out_vals = min_val;
}
