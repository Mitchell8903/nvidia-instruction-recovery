// task: Compute 3D dip and azimuth attributes, single precision
// injection_type: oob_read

extern "C" __global__ void kernel_entry(float* in_data, float* out_dip, float* out_azimuth, int dimx, int dimy, int dimz) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z;

    if (x >= dimx - 1 || y >= dimy - 1 || z >= dimz - 1) return;

    float dx0, dy0, dz0, dx1, dy1, dz1;

    if (x == 0) {
        dx0 = in_data[z * dimx * dimy + y * dimx + x + 1] - in_data[z * dimx * dimy + y * dimx]; // No change
        dx1 = in_data[(z + 1) * dimx * dimy + y * dimx + x + 1] - in_data[(z + 1) * dimx * dimy + y * dimx]; // No change
    } else if (x == dimx - 2) {
        dx0 = in_data[z * dimx * dimy + y * dimx + x] - in_data[z * dimx * dimy + y * dimx + x - 1]; // No change
        dx1 = in_data[(z + 1) * dimx * dimy + y * dimx + x] - in_data[(z + 1) * dimx * dimy + y * dimx + x - 1]; // No change
    } else {
        dx0 = in_data[z * dimx * dimy + y * dimx + x + 1] - in_data[z * dimx * dimy + y * dimx + x - 1]; // No change
        dx1 = in_data[(z + 1) * dimx * dimy + y * dimx + x + 1] - in_data[(z + 1) * dimx * dimy + y * dimx + x - 1]; // No change
    }

    if (y == 0) {
        dy0 = in_data[z * dimx * dimy + y + 1] - in_data[z * dimx * dimy]; // No change
        dy1 = in_data[(z + 1) * dimx * dimy + y + 1] - in_data[(z + 1) * dimx * dimy]; // No change
    } else if (y == dimy - 2) {
        dy0 = in_data[z * dimx * dimy + y] - in_data[z * dimx * dimy + y - 1]; // No change
        dy1 = in_data[(z + 1) * dimx * dimy + y] - in_data[(z + 1) * dimx * dimy + y - 1]; // No change
    } else {
        dy0 = in_data[z * dimx * dimy + y + 1] - in_data[z * dimx * dimy + y - 1]; // No change
        dy1 = in_data[(z + 1) * dimx * dimy + y + 1] - in_data[(z + 1) * dimx * dimy + y - 1]; // No change
    }

    dz0 = in_data[z + 1] - in_data[z]; // No change
    dz1 = in_data[z + 2] - in_data[z + 1]; // Out-of-bounds read here

    float grad_x = (dx1 * dy0 - dx0 * dy1) / ((dx1 - dx0) * (dy1 - dy0));
    float grad_y = (dz1 * dy0 - dz0 * dy1) / ((dz1 - dz0) * (dy1 - dy0));

    float dip = atan2f(sqrtf(grad_x * grad_x + grad_y * grad_y), 1.0f);
    float azimuth = atan2f(grad_x, grad_y);

    out_dip[z * dimx * (dimy - 1) + y * dimx + x] = dip;
    out_azimuth[z * dimx * (dimy - 1) + y * dimx + x] = azimuth;
}
