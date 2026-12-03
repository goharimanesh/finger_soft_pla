// Parametric Soft PLA PneuNet finger (OpenSCAD) - identical to design/generate_geometry.py
// Units: mm. x = finger axis (inlet at x = 0), y = width, z = height (base on the build plate).
// Export: F6 (render) -> File > Export > STL / 3MF.

W   = 20.0;   // width
H   = 18.0;   // total height
tb  = 3.0;    // strain-limiting base thickness
t   = 1.2;    // chamber wall thickness (= 3 perimeters x 0.4 mm extrusion width)
N   = 8;      // number of chambers
lc  = 8.0;    // chamber length (outer, incl. walls)
g   = 2.0;    // gap between chambers
Lr  = 12.0;   // root (clamp) block length
cw  = 4.0;    // air channel width
chh = 3.0;    // air channel height

L = Lr + N*lc + (N-1)*g;          // total length (90 mm with the default values)
function x0(i) = Lr + i*(lc + g); // start of chamber i

difference() {
    union() {
        translate([0, -W/2, 0]) cube([L, W, tb]);                 // strain-limiting base
        translate([0, -W/2, 0]) cube([Lr, W, H]);                 // root / clamp block
        for (i = [0:N-1]) translate([x0(i), -W/2, 0]) cube([lc, W, H]);   // chamber shells
        for (i = [0:N-2])                                          // bridge tubes over the channel
            translate([x0(i) + lc, -cw/2 - t, 0]) cube([g, cw + 2*t, tb + chh + t]);
    }
    for (i = [0:N-1])                                              // chamber cavities
        translate([x0(i) + t, -W/2 + t, tb]) cube([lc - 2*t, W - 2*t, H - t - tb]);
    // main air channel: inlet at x = 0 up to the inside of the last chamber
    translate([-0.01, -cw/2, tb]) cube([x0(N-1) + t + 0.01, cw, chh]);
}
