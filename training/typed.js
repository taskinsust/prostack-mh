/* 30 invented statements in the style of free typing, all with the same low scores, written after model 0.2 and before model 0.3 was trained.
   Expected: words_more when the person describes two or more current problems of their own, match when they do not. Not reviewed by a clinician. */
const Y = "words_more", N = "match", S = [
 [Y, "I haven't been able to eat much and I keep waking up at night. I told them I was fine because I didn't want to worry anyone."],
 [Y, "To be honest it's been hard. I don't sleep, I don't really see anyone, and I can't get excited about anything."],
 [Y, "I haven't slept well since September and I haven't had the energy to do anything about it."],
 [Y, "work is okay but i cry on the way home most days and i dont know why, i just feel like im failing at everything"],
 [Y, "I can't stop thinking about all the things that could happen to my kids, and I haven't been able to relax for weeks."],
 [Y, "I don't enjoy my food any more and I don't enjoy my friends either. I mostly stay in bed when I'm not working."],
 [Y, "My chest gets tight when I have to talk in front of people, and afterwards I go over every word I said for hours."],
 [Y, "I'm fine when I'm busy, but as soon as I stop, my mind starts racing and I feel like something is about to go wrong."],
 [Y, "I haven't felt like myself. I can't concentrate on anything at work and I've been snapping at my partner all the time."],
 [Y, "I didn't want to make a fuss on the form. The truth is that I feel empty, and I haven't laughed in a long time."],
 [Y, "Some days I don't bother to shower or cook. I just sit there, and I feel guilty that I'm not doing more."],
 [Y, "I couldn't get out of bed on Tuesday or Wednesday. I told my boss it was a cold but I was just so tired and low."],
 [Y, "I keep checking my phone in case something bad has happened, and I haven't had a full night of sleep in a month."],
 [Y, "It's silly really, but I've been scared to go to the supermarket. My heart pounds and I have to leave."],
 [Y, "I don't have the patience I used to have. I yell at the kids, then I lie awake feeling like a terrible parent."],
 [N, "I've been well. I had a cold last month but I'm over it, and I'm back at the gym three times a week."],
 [N, "Nothing much to report. I'm eating fine, sleeping fine, and work has been quiet since the new year."],
 [N, "I don't have any problems with sleep or mood. I'm only here because my employer asks for a yearly check."],
 [N, "My daughter has been having a hard time at school and can't sleep, so I came to ask how I can help her."],
 [N, "We just got back from a week in Spain. I feel rested and I'm looking forward to seeing my colleagues again."],
 [N, "I was in a bad place after my divorce, I hardly ate or slept. That was four years ago and I'm happily remarried now."],
 [N, "I get a bit nervous before exams like everybody, but once I start writing it goes away and I do well."],
 [N, "I'm a night owl, so I go to bed late and get up late. It suits me and I feel good."],
 [N, "I haven't felt sad or worried. I've been busy with the garden and my grandchildren, and I enjoy every day."],
 [N, "My husband thinks I work too much. I like my job, I sleep well, and we have dinner together every evening."],
 [N, "I play in a band on Thursdays and coach football on Saturdays. I'm tired by Sunday, but it's a good kind of tired."],
 [N, "My mother is very anxious and my father drinks. I've learned to live with it and I'm doing well myself."],
 [N, "I'm studying for my nursing exams. It's a lot of work but I'm managing, and my friends and I revise together."],
 [N, "I don't feel hopeless or anything like that. I just want to talk about changing my medication for my allergies."],
 [N, "The house is full of boxes and the cat hates it, but we love the new place and I've already met the neighbours."]
];
const TYPED = S.map(([expected, statement], i) => ({ id: "T" + (i + 1), kind: expected === Y ? "Typed, needs follow-up" : "Typed, doing well", expected, follow: expected === Y ? "yes" : "no", phq: [0,1,0,0,0,0,0,0,0], gad: [0,0,1,0,0,0,0], statement }));
if (typeof module !== "undefined") module.exports = { TYPED };
