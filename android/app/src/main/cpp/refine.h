/// @file
/// Offline refinement of the live Stella map while mapping is paused.

#pragma once

namespace stella_vslam {
class system;
}

/// Disables loop detection and mapping, then waits up to 30 seconds for ongoing loop adjustment.
/// Call pocket_resume() before continuing live mapping.
void pocket_freeze(stella_vslam::system* slam);

/// Runs local bundle adjustment on eligible keyframes while mapping is paused. The optional
/// synchronous tick reports traversal progress, including skipped frames. Returns the number of
/// completed adjustments.
int pocket_local_ba(stella_vslam::system* slam, void (*tick)(int done, int total, void* user), void* user);

/// Ranks distant keyframes by visual word similarity and applies geometrically verified graph
/// corrections. Returns the number of accepted loops. The optional tick receives the current
/// traversal position and total.
int pocket_search_loops(stella_vslam::system* slam, void (*tick)(int done, int total, void* user), void* user);

/// Re-enables loop detection and mapping after offline refinement.
void pocket_resume(stella_vslam::system* slam);
