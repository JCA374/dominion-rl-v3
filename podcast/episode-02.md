# Episode 02: Why winning stopped teaching c2 anything

Last time, our best network, see two, had just reached seventy-one and a half percent against the old champion, the best result in this project so far. Since then, the run kept going, but over its last hundred iterations it made no further progress. It had flattened out.

A separate project tried a shortcut. They trained a search-based teacher to grade good and bad moves, then added those grades to ordinary reinforcement learning. It didn't help. Plain reinforcement learning alone reached fifty-one point four percent against see two over four thousand games, and adding the teacher's grades did worse, forty-nine point nine percent. Neither was promoted.

So on the evening of December the second we started a new push, forty-eight hours on the clock. Before training anything, we asked two outside expert models the same question with the same evidence, wanting a diagnosis before another guess.

They agreed on three things. First, eighty-five percent of see two's training games were against opponents it already beats comfortably, winning anywhere from about seventy to over ninety percent against them. A network learns from the gap between what it expected and what happened. When it already wins almost every game, there's little surprise left and little signal about what to improve, so it was mostly polishing wins it had already secured, instead of fighting out the close games.

Second, about a fifth of its games forced its opening buys, as a drill meant to teach it certain cards. That dragged its measured score below fifty percent in exactly those games, muddying the overall picture.

Third, its updates had become tiny. There's a number called KL divergence that measures how much a network's behaviour changes after one training step. see two's was about zero point zero zero three, a very small step. One expert noticed that number had been measured partway through an update rather than at the end, so we measured the finished update instead and got about zero point zero zero five. Still small, but now we trust it.

The other expert caught two bugs. The training script silently ignored the setting that widens a network when it started from a saved one. And running two large training jobs at once risked running out of memory on a laptop with only seven gigabytes of memory.

We also had to decide what to train. The networks built completely from scratch are about twenty points weaker than see two, and the buy-value student has been flat for twenty-five rounds. Neither could close that gap in forty-eight hours. The model with the most room to improve was see two itself, specifically a wider copy of it.

So we built it a new training league. Most of its games are now against a frozen copy of itself, a frozen copy of its earlier version, and its own past snapshots. Some older opponents are kept around as an anchor, with the rest ordinary self-play. No forced buys this time, and a slightly higher learning rate.

Then we split the run in two, to test the width question directly. For the first twelve hours, two versions train on the exact same stream of games, for a fair comparison. We first ran them side by side, but after about forty minutes the laptop ran out of memory and the wide one was killed, exactly the risk one expert had warned about. So now they take turns, six hours each, picking up from where they stopped. The narrow version is see two exactly as it already was. The wide version has see two widened by about half again, using a technique called net to net.

Here's how that works. When you widen a network, you'd like the bigger version to start out behaving exactly like the smaller one, so you don't throw away what it already learned. Net to net copies each new neuron from an existing one, then splits that neuron's outgoing connections between the original and its copy, in uneven random fractions that still add up to the original amount. At the instant you widen it, the network computes exactly the same thing as before. But because the split was random, the two copies are free to drift apart during training and learn different things. We checked this carefully. The widened network made the identical four thousand eight hundred and sixty-seven decisions as the original on a test set. And it scored exactly fifty percent against it over two hundred games, a perfect draw, exactly what two identical players should produce.

The wide version has more to compute, so it runs about one and a half times slower, which is why we compare the two at equal computing time, not equal iterations. A Gemini worker model wrote the widening script for us, and a Claude-based worker built the new charts that show the two versions side by side. We reviewed both ourselves before trusting them.

At the twelve hour mark, we'll evaluate both versions on at least a thousand fresh game boards, never seen in training, playing both sides of the table. As a sanity check, a script that plays see two against an identical copy of itself scores exactly fifty percent, so we know the measurement itself is unbiased. Whichever version is ahead keeps training for the remaining roughly thirty-six hours. To actually replace see two at the end, the winner needs to beat it between fifty-three and fifty-five percent on two thousand or more fresh games, without losing ground against the older opponents.

Right now, in these first few minutes, both versions sit at around fifty percent against see two on small, hundred-game checks, which wobble by about five points either way just from chance. Nothing to read into yet.

Next time, the twelve hour verdict. Which version pulled ahead, and whether the real bottleneck these last hundred iterations was the network's width, or the games it was learning from.
