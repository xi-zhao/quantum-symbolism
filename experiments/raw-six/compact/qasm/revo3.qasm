OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(4.4291894583450535) q[0];
measure q[0] -> m[0];
