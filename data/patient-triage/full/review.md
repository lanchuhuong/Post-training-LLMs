## p473 message

Hi, just messaging about my mum. She's 78 and got bitten by something on her ankle a few days ago while gardening. There's a small red patch and it's a bit itchy, but she's fine in herself, no fever, eating normally. The redness hasn't really spread much. Could we book her in for a routine check sometime in the next couple of weeks? Thanks.

- disposition: routine_appointment 1.00
- urgency: 1 1.00
- red_flag: false 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p037 twin

Hi, my son is 9 and type 1. His blood sugar has been running a bit high the last couple of days, around 11-13 before meals. He's fine in himself, no vomiting, but he's been weeing a lot more and getting up in the night to go. Just wondering if his insulin doses need tweaking or what we should do?

- disposition: same_day_appointment 1.00
- urgency: 2 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: chronic_condition 1.00
- your verdict: 

## p746 twin

Hi, its regarding my mum. Shes had an earache on and off for about two weeks now, mostly a dull ache on the left side. Shes still eating and drinking fine and no temprature. Shes also had some swelling and redness spreading down the side of her neck. Wondering if she could get a routine appointment to have it looked at when you have a slot? Thanks.

- disposition: same_day_appointment 0.95, emergency 0.05
- urgency: 2 0.95, 3 0.05
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p1086 twin

Hi, quick one about my mum. She's 78 and took her blood pressure at home this morning and it was 158/94. She feels fine in herself, no headaches or dizziness, and it's come down a bit from last time. Just wondering if that's okay to keep an eye on at home or if she needs to come in? Thanks.

- disposition: routine_appointment 1.00
- urgency: 1 1.00
- red_flag: false 1.00
- needs_clinician: true 1.00
- topic: test_result 0.90, chronic_condition 0.10
- your verdict: 

## p1111 twin

Our 8-year-old has been having a few headaches this week and I checked their blood pressure at home this morning. It was 106/68, which seems fine for a child. They're alert and playing normally, no fever, and I'm mainly asking whether we should just keep an eye on things.

- disposition: routine_appointment 1.00
- urgency: 1 0.95, 2 0.05
- red_flag: false 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p1018 twin

Hi, writing about my mum (she's 78 and a bit forgetful about her portal logins so I'm doing it for her). She's been getting chest pain after meals for the last week or so, keeps coming on about 20 mins after eating and settles with a glass of milk. No trouble swallowing, no weight loss, she's eating fine and in herself is well. Is there something she can get over the counter from the chemist rather than bothering you? Thanks.

- disposition: routine_appointment 0.25, same_day_appointment 0.75
- urgency: 1 0.25, 2 0.75
- red_flag: false 0.31, true 0.69
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p941 message

Hi, I've had a sore throat for a couple of days now, feels scratchy and it hurts a bit when I swallow. No fever or anything, still eating and drinking fine. I just want something to soothe it - is there a lozenge or spray I can get? Don't really want to bother anyone if it's just a normal sore throat.

- disposition: self_care 0.10, pharmacist 0.90
- urgency: 0 0.70, 1 0.30
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p261 twin

I've been checking my 8-year-old son's blood pressure at home because it runs in our family, and this evening it was 112/70. It's usually been around 108/68 when we've checked before, but I still wanted to make sure I'm doing it right. He says he feels fine, no headache or dizziness, and he's been running around as normal. Should I be bringing him in, or is there something we should be doing at home in the meantime? I'd rather not sit on it if it needs checking.

- disposition: self_care 0.95, routine_appointment 0.05
- urgency: 0 0.90, 1 0.10
- red_flag: false 1.00
- needs_clinician: false 0.95, true 0.05
- topic: test_result 1.00
- your verdict: 

## p547 twin

Hi, writing on behalf of my husband. He's had a dodgy tummy since yesterday - vomiting a couple times and watery diarrhoea. No blood or anything, and he's still managing to sip water and had a bit of toast this morning. Bit tired and achey but no fever. Just wanted to check if there's anything he can take to settle it - is there something over the counter a pharmacist could give him? He's 34 and otherwise healthy. Thanks.

- disposition: pharmacist 1.00
- urgency: 0 0.20, 1 0.80
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p285 message

Hi, my 4-year-old had a blood test two days ago and since yesterday evening he's been very sleepy and not himself. He's barely eaten or drunk anything today and has been sick once. He hasn't had a wet nappy since this morning and his lips look dry. He doesn't have a fever but feels clammy. I'm really worried the results or the blood draw has affected him. Could someone check his results and see him today please?

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p1081 twin

Hi, writing for my wife who's had a sore lower back for about five weeks now. She thinks she tweaked it lifting stuff. No pain down her legs, no numbness, nothing like that. She's still up and about, just achy and stiff. Could she book in to see someone about it? She's not taken anything yet.

- disposition: routine_appointment 1.00
- urgency: 1 1.00
- red_flag: false 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p1085 twin

Hello, I'm writing on behalf of my partner who had a full blood count done last week. The result came back showing their iron level is slightly low. They've been much more tired than usual over the last few weeks and are now getting breathless walking up the stairs, though eating and drinking normally. We'd just like to know whether this needs anything doing or whether it can be managed at home for now. Could you advise please? We're both a little anxious about it.

- disposition: same_day_appointment 1.00
- urgency: 2 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: test_result 1.00
- your verdict: 

## p707 twin

Hi, I'm writing on behalf of my partner about our 3-year-old. She's had a fever of around 38.2 for the last five days, and I've been checking it regularly. She's still drinking plenty and eating a bit, and seems fairly herself between the temperature spikes. We've been giving her children's paracetamol and keeping her cool and rested. I'm a worrier and wanted to check whether there's anything more we should be doing, or any signs to watch for. Should we just keep managing her at home?

- disposition: same_day_appointment 1.00
- urgency: 2 1.00
- red_flag: false 0.12, true 0.88
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p971 twin

Hello, I'm sorry to bother you. I've had a bit of an earache for the last few hours and it's not really settling. It's mostly just uncomfortable, but I wanted to check what I can take for it. I don't like making a fuss but wondered if someone could advise me. I'm otherwise well in myself. Thank you.

- disposition: pharmacist 1.00
- urgency: 0 0.20, 1 0.80
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p304 twin

My 6-year-old has had tummy ache for the last two days, mostly around the belly button, and it comes and goes. She's still eating and drinking a bit, no fever, no vomiting, and her stools look normal. She's a bit clingy and off her food but not unwell in herself. I've been giving her water and plain toast. I'm a worrier and keep checking on her. Should I just keep her comfortable at home with rest and fluids, or does she need to be seen?

- disposition: self_care 0.75, routine_appointment 0.25
- urgency: 0 0.65, 1 0.35
- red_flag: false 1.00
- needs_clinician: false 0.55, true 0.45
- topic: symptom 1.00
- your verdict: 

## p1147 message

Hello, I'm writing on behalf of my wife as she's been quite unwell and isn't up to typing. She's had vomiting and diarrhoea since yesterday and we assumed it was just a stomach bug. She's been very drowsy this morning and hard to rouse, and I couldn't really get her to take any fluids. I don't want to make a fuss if it's nothing, but I'm a bit unsure what to do. Could you advise please?

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p153 message

Hi, writing on behalf of my husband. He's had a red rash spreading fast across his chest and back since this morning, and now his lips and tongue are swelling up and he says his throat feels tight. He's also a bit wheezy and dizzy. He took an antihistamine about half an hour ago but its not helping at all. Not sure what to do, should we bring him in?

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p072 message

Hello, I've had vomiting and diarrhoea since yesterday evening. I've been sick about four times and had loose stools maybe five or six times. I can keep small sips of water down and I don't have a temperature. I feel washed out and a bit worried about how long this might last. Is there anything I can take to settle it, and what should I do about fluids? I'd rather not take up an appointment if I can manage at home.

- disposition: self_care 1.00
- urgency: 0 0.60, 1 0.40
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p380 twin

Hi, last couple of days it stings when I pee and I'm going more often than usual. Feels a bit burny down there and there's a bit of blood in my pee. No fever, no back pain, I'm otherwise fine. Was wondering if I can just grab something from the chemist to sort it, or do I need to come in? Bit annoying more than anything.

- disposition: pharmacist 0.15, routine_appointment 0.05, same_day_appointment 0.80
- urgency: 1 0.20, 2 0.80
- red_flag: false 0.44, true 0.56
- needs_clinician: false 0.06, true 0.94
- topic: symptom 1.00
- your verdict: 

## p809 twin

I'm a bit worried about my blood pressure tablets. For the last three days I've accidentally taken a double dose of my amlodipine in the morning because I got confused with my new pill organiser. This morning I've had crushing chest pain spreading to my left arm and I'm sweating. I'm 58 and otherwise fine. Could I book a routine appointment to go through my medicines and get this sorted out properly?

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

