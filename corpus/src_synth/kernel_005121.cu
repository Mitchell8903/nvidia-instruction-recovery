// task: Search `float` array for first element with specific properties defined by a `union`
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   arr - input float array; props - union of properties to match
// bounds: arr has at least 'size' elements; size > 0
// launch: grid-stride loop, any launch config is valid

union Properties {
    struct {
        float min_val;
        float max_val;
    } range;
    struct {
        float target_value;
        float tolerance;
    } epsilon;
};

__device__ bool matchProps(float value, union Properties props) {
    if (props.range.min_val <= value && value <= props.range.max_val) {
        return true;
    }
    if (fabsf(value - props.epsilon.target_value) <= props.epsilon.tolerance) {
        return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(float* arr, int size, union Properties props, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    float value = arr[idx];
    bool match = matchProps(value, props);

    // Reduce to single thread
    __shared__ int shared_result;
    if (threadIdx.x == 0) {
        shared_result = -1; // Not found initially
    }
    __syncthreads();

    if (match && shared_result == -1) {
        atomicMin(&shared_result, idx);
    }

    *result = shared_result;
}
