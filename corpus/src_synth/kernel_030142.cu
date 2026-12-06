// task: Compute 3D orientation test for double points (p1, p2, p3, p4)
// injection_type: raw_data_race

// args:   p1x, p1y, p1z - coordinates of point 1, p2x, p2y, p2z - coordinates of point 2, p3x, p3y, p3z - coordinates of point 3, p4x, p4y, p4z - coordinates of point 4
// bounds: none
// launch: none

extern "C" __global__ void kernel_entry(double *p1x, double *p1y, double *p1z, double *p2x, double *p2y, double *p2z, double *p3x, double *p3y, double *p3z, double *p4x, double *p4y, double *p4z) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 1) {
        double v1x = (*p2x - *p1x);
        double v1y = (*p2y - *p1y);
        double v1z = (*p2z - *p1z);

        double v2x = (*p3x - *p1x);
        double v2y = (*p3y - *p1y);
        double v2z = (*p3z - *p1z);

        double v3x = (*p4x - *p1x);
        double v3y = (*p4y - *p1y);
        double v3z = (*p4z - *p1z);

        __syncthreads(); // Move syncthreads here to introduce the race

        double d = v1y*v2z - v1z*v2y;
        double e = v1z*v2x - v1x*v2z;
        double f = v1x*v2y - v1y*v2x;

        double g = v3y*e - v3z*f;
        double h = v3z*d - v3x*e;
        double i = v3x*f - v3y*d;

        *p4x = g / (i * i + h * h + d * d);
        *p4y = h / (i * i + h * h + d * d);
        *p4z = i / (i * i + h * h + d * d);
    }
}
