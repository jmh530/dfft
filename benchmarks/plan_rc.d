/// Import alongside plan_ops for one-off and prepared RC transforms. Scratch uses RC storage. Mir allocation errors propagate.
module plan_rc;

import plan_ops : PlanOperation;
import mir.rc.array : RCArray;
static import real_rc, complex_rc;

alias rcFft = complex_rc.rcFft;
/// $(D plan.rcFft(x)) transforms N complex samples into N complex bins.
/// Returns an RC slice for Mir vectors or an RCArray for arrays. Invalid lengths give an empty owner.
alias rcFft = PlanOperation!(false, false).counted!RCArray;

alias rcIfft = complex_rc.rcIfft;
/// $(D plan.rcIfft(x)) transforms N complex bins into N normalized complex samples.
/// Returns an RC slice for Mir vectors or an RCArray for arrays. Invalid lengths give an empty owner.
alias rcIfft = PlanOperation!(false, true).counted!RCArray;

alias rcRfft = real_rc.rcRfft;
/// $(D plan.rcRfft(x)) transforms N real samples into N / 2 + 1 complex bins.
/// Returns an RC slice for Mir vectors or an RCArray for arrays. Invalid lengths give an empty owner.
alias rcRfft = PlanOperation!(true, false).counted!RCArray;

alias rcIrfft = real_rc.rcIrfft;
/// $(D plan.rcIrfft(x)) transforms N / 2 + 1 complex bins into N normalized real samples.
/// Returns an RC slice for Mir vectors or an RCArray for arrays. Invalid lengths give an empty owner.
alias rcIrfft = PlanOperation!(true, true).counted!RCArray;
