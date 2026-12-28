OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(-0.62869150794747442) q[0];
rz(24.96322536268827) q[0];
ry(1.3973941092376485) q[0];
measure q[0] -> m[0];
