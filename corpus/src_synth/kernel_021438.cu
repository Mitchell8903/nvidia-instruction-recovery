// task: Update half precision grey wolf positions (X = (X1+X2+X3)/3)
// injection_type: oob_read

// args:   X1: pointer to grey wolf position 1, X2: pointer to grey wolf position 2, X3: pointer to grey wolf position 3, N: number of positions
// bounds: N > 0, X1, X2, X3 are valid pointers to arrays of N elements of type float
// launch: grid-stride loop, exactly one block

extern "C" __global__ void kernel_entry(float* X1, float* X2, float* X3, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float sharedX[3];
    sharedX[0] = X1[idx];
    sharedX[1] = X2[idx];
    sharedX[2] = X3[idx];

    __syncthreads();

    // Introduce out-of-bounds read by accessing one past the end of sharedX
    float sum = sharedX[0] + sharedX[1] + sharedX[3];  // Accessing sharedX[3], which is out-of-bounds

    X1[idx] = sum / 4.0f;  // Divide by 4 to correct for the extra value
}
