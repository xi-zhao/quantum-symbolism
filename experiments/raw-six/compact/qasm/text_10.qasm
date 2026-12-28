OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(2.4809513322515686) q[0];
measure q[0] -> m[0];
