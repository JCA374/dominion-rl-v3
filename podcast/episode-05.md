# Episode 05: A new best network

Forty eight hours ago we set out to beat see two, our best Dominion network. Tonight the answer is in, and it is yes.

Here is how we decided, because the deciding is the part that makes the answer trustworthy. During training we checked the new network every hundred iterations, on a thousand practice games. Over the last day those checks sat between fifty three and fifty seven percent. But a network that looks good on the games you keep checking can fool you. So we had set aside two piles of game boards that training never touched.

The first pile chose the checkpoint. Six of the strongest candidates played a thousand boards each, both sides of the table. Iterations thirty two hundred and thirty four hundred tied at fifty seven percent. We took thirty two hundred.

The second pile was sealed until tonight, and it got exactly one look. Two thousand boards, four thousand games, the new network against see two. It won fifty five point seven percent. The uncertainty range runs from fifty four point four to fifty seven. Every part of it sits above our goal of fifty three.

Then the second question. Did it get better against see two by getting worse against everything else? We played both networks against the older opponents on the same fresh boards. Against the old champion, the new one scores seventy two percent, where see two scores sixty nine. Against the earlier network see one, fifty six against fifty. Against the genetic algorithm, they are level, at about eighty nine percent each.

One check came out close. Against the network trained from scratch, the first small test had the new one two points behind, just past our limit. Two points on five hundred boards is within the noise, so we did not move the bar. We measured it properly instead, on two thousand boards, comparing the two networks board by board. The gap shrank to less than one point, with zero inside its range. So it passes.

That makes it official. The new network is the best one this project has made.

What did it take? Not a bigger network on its own. Not the search teacher's labels, which made things worse. The change that worked was simple. Let the reward for winning reach further back through the game, about fifty decisions instead of twenty. Weight the network's own guess of who is winning more heavily. And practice mostly against the best opponents, including frozen copies of itself as it improved. The Gemini expert proposed the first two, and both experts suggested the ladder of frozen copies.

Two things are still open. The new network is half again as wide as see two, so it takes a little more computing per move. And it has not yet been plugged into the program that plays the real game on Steam. That is a decision for another day.

Thanks for listening.
