OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
creg m[1];
ry(2.450104542408325) q[0];
measure q[0] -> m[0];
