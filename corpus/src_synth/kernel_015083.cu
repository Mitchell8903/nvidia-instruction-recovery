// task: Perform track finding using a segment-based approach (float)
// injection_type: oob_read

// args:   data - input float array, points - output int array
// bounds: data has at least n elements, points can be written to anywhere
// launch: grid size is (n/256 + 1) x 1, block size is 256

extern "C" __global__ void kernel_entry(float* data, int* points, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gSize = blockDim.x * gridDim.x;

    for (int i = tid + bid * blockDim.x; i <= n; i += gSize) { // Changed < to <=
        // Example operation: find the minimum value in the array
        float minVal = data[i];
        int minIdx = i;

        for (int j = i - 1; j >= 0 && j >= i - blockDim.x; --j) {
            if (data[j] < minVal) {
                minVal = data[j];
                minIdx = j;
            }
        }

        // Store the minimum value and its index in shared memory
        extern __shared__ float s_minVal[];
        extern __shared__ int s_minIdx[];

        s_minVal[tid] = minVal;
        s_minIdx[tid] = minIdx;

        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                if (s_minVal[tid + stride] < s_minVal[tid]) {
                    s_minVal[tid] = s_minVal[tid + stride];
                    s_minIdx[tid] = s_minIdx[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            points[bid] = s_minIdx[0];
        }
    }
}
