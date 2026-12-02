// Project formatters: how this project's run events read in the log.
window.eventText = function (e) {
  const p = (x) => (x == null ? '–' : (100 * x).toFixed(1) + '%');
  switch (e.kind) {
    case 'run_start':
      if (e.config && e.config.frozen) {                 // the c2-league A/B (c3a/c3b today, or a later run like it)
        const src = (e.init_from || '').replace(/^opponents\//, '');
        return [`Run ${e.run} started: c2 league (${e.config.nh} hidden units)`,
                `From ${src || 'scratch'}, ${(e.config.games || 0).toLocaleString()} games/iteration, frozen opponents ` +
                `${e.config.frozen}, eval vs ${e.config.eval_vs || '–'}, stream seed ${e.config.seed || e.run}.`];
      }
      return [`Run started from rl-v1's checkpoint (iteration 2,219)`, `With the 115 helper inputs at zero weight: ${e.config.games.toLocaleString()} games per PPO iteration.`];
    case 'init_check': return [`${e.run}: startup check`, `New net matches its source: weights equal source ${e.weights_equal_source}, mean |ratio error| ` +
      `${Number(e.mean_abs_ratio_err).toExponential(2)} over ${e.decisions.toLocaleString()} recorded decisions (should be ≈ 0: same policy as its source at iteration 0).`];
    case 'note': return ['Note', e.text];
    case 'init_eval': return ['Iteration 0 evaluated (rl-v1 checkpoint, widened)', e.eval];
    case 'goal_best': return [`New best against the GA base: iteration ${e.iter}`, `${p(e.check.score)} on ${e.check.n} evaluation games. ${e.eval}\nBest of many evaluations: flattered by luck (winner's curse). The goal checks are the real measure.`];
    case 'stage_start': return [`Stage started: ${e.stage} (iteration ${e.iter})`, e.expect ? 'Expected: ' + e.expect : ''];
    case 'stage_pass': return [`✅ Stage done: ${e.stage} (iteration ${e.iter})`, `${e.why}. ${e.eval || ''}`];
    case 'stage_cap': return [`Stage ${e.stage} used its budget (iteration ${e.iter}); moving on`, `${e.why}. ${e.eval || ''}`];
    case 'run_resume': return [`Run resumed at iteration ${e.iter}`, e.stage ? `Stage: ${e.stage}.` : ''];
    case 'progress': {
      const bits = [];
      if (e.eval_vs_c2 != null) bits.push(`vs frozen c2 ${p(e.eval_vs_c2)}`);
      if (e.eval_GA_base != null) bits.push(`vs GA base ${p(e.eval_GA_base)}`);
      if (e.eval_champion != null) bits.push(`vs rl-v1 champion ${p(e.eval_champion)}`);
      return [`${e.run}: iteration ${e.iter.toLocaleString()}${e.hours != null ? ` (${(+e.hours).toFixed(1)} h)` : ''}`,
              (bits.join(' · ') || 'progress update') + ' (single noisy evaluation; see the Training chart for the trend).'];
    }
  }
  return null;
};
