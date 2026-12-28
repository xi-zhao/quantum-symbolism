OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(0.58738363686333162) q[0];
measure q[0] -> m[0];
