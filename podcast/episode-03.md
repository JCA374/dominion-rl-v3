# Episode 03: The twelve hour verdict, and an idea that made things worse

Last time we split our best network, see two, into two versions. One stayed as it was. The other was made half again as wide. Both trained in a new league, where most games are against a frozen copy of see two itself. Here is what the night brought.

First, the plain version. We checked it against see two every hundred iterations, on a thousand fresh games each time. The scores were fifty one point seven percent, then forty nine, then fifty two, then fifty, fifty, and fifty. Eight hundred iterations, and it never moved. A coin would have done about as well at telling them apart.

That flat line set off a second line of work. We asked the Gemini expert for a plan B, in case the wide version was flat too. Its first choice was to use a search teacher. That is a slow player that tries each possible buy many times in simulated games, and it beats see two about sixty two percent of the time. We already had four hundred thousand positions where the teacher had graded every candidate buy. The idea was to nudge see two toward the buys the teacher liked, while a leash kept it close to its old self.

A Claude worker wrote the experiment, and it took about fifteen minutes to run. The result was clear, and it went the wrong way. With a tight leash, the new network scored about fifty percent against see two. Loosen the leash, and it fell to forty six percent, then forty three. The more it listened to the teacher, the worse it played. Gemini's explanation is that the teacher only graded buys. Most of the decisions in a game are about which action card to play. Nothing held those steady, so improving the buys quietly damaged everything else. We dropped the idea.

Meanwhile the plain version was clearly stuck, so we gave the machine to the wide version three hours early. Then came the real test. Both versions were matched at equal computing time, about sixteen hours of processor time each. Each played a thousand game boards against see two, on both sides of the table. These boards had been set aside and never used in training. That matters, because an earlier check by the Codex expert found that thirty of our test boards had slipped into training.

The plain version scored fifty point eight percent. The wide version scored fifty one point nine. The difference is about one point, and the uncertainty is bigger than that. So the honest verdict is that neither version clearly beats see two yet. The wide one is ahead, though, and it passed the bar we had set in advance, so the next run starts from it.

That run is called see three see. It changes how far back the network looks when it hands out credit for a win. A player makes about a hundred and forty decisions in a game. Until now, credit faded after about twenty of them, which is only two or three turns. So a good buy early in the game barely got rewarded for the win it set up. The new setting stretches that to about fifty decisions. We also give the network's own prediction of who will win more weight in training, and half of its games are now against frozen see two.

It has a bit more than a day to show it can beat see two by three points or more. We'll check it every few hundred iterations, on boards it has never seen.
