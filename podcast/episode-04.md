# Episode 04: The first real edge over c2

For two days now, every attempt to beat our best network, see two, ended in a coin flip. Today that changed.

The run we started at five thirty this morning is called see three see. It began from the wider network, and it changed one thing in how training hands out credit. A player makes about a hundred and forty decisions in a game of Dominion. Before, the reward for a win faded after about twenty of those decisions, two or three turns. A good buy on turn three was barely connected to the win it set up on turn fifteen. Now the credit reaches about fifty decisions back. We also told the network to take its own prediction of who is winning more seriously. Both ideas came from the Gemini expert, as its second choice, after its first choice made things worse.

Here is how it went. Every hundred iterations we play the new network against see two on a thousand games, on both sides of the table. At one hundred and two hundred iterations it scored fifty one point seven percent, which is noise. At three hundred, fifty three point eight. At four hundred, fifty four point seven. Then fifty three point four, fifty three point seven, fifty three point one, fifty four point eight and fifty three point four. That is seven checks in a row above fifty percent. In each of them, even the low end of the uncertainty range sits above an even match.

We also made sure it did not get there by forgetting older lessons. On the same boards, it beats the old champion seventy three percent of the time, just like see two, and the genetic algorithm about eighty eight percent of the time, also just like see two. So it is not a specialist that only exploits see two. It plays as well as before against everyone else, and better against see two.

Once it was clearly ahead, we followed advice both experts had given. A frozen copy of the new network, from iteration four hundred, joined its training league. Now part of its practice is against a player at its own new level, not only against the one it already beats.

We also rebuilt the project homepage. It now shows one thing clearly, every check against see two, with its uncertainty, and a plain word for each one. Ahead, behind, or too close to call. A Claude worker built it, and the Codex expert reviewed it. The Gemini expert could not, because its quota ran out for the next few days.

What happens next. The run has about a day left. We keep checking it every hundred iterations. At the end, we pick the best checkpoint on a set of game boards we reserved and never trained on. Then comes one final test on two thousand more sealed boards. To replace see two, the new network needs at least fifty three percent there, with the whole uncertainty range above fifty. Right now it is on course, but the sealed test is the one that counts.
