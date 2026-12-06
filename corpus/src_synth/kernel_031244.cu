// task: Vector AXPY (double, y=a*x+y, in-place)
// injection_type: safe

// args:   a(double), x(double*), y(double*), n(int)
// bounds: x, y are at least n elements long
// launch: any

extern "C" __global__ void kernel_entry(double a, double *x, double *y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    y[idx] += a * x[idx];
}
