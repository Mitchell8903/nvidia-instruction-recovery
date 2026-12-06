// task: Compute IyIt product (double, Iy*It)
// injection_type: oob_read

// args:   a: double array, b: double array, c: output array
// bounds: a and b have at least n elements each
// launch: grid size (1, 1, 1), block size (block_size, 1, 1)

extern "C" __global__ void kernel_entry(double* a, double* b, double* c, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) { // Out-of-bounds read introduced here
        c[idx] = a[idx] * b[idx];
    }
}
