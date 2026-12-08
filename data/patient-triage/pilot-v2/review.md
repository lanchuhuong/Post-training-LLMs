## p052 twin

Hello, sorry to bother you. My little boy is 7 and has had a bit of a cough for about seven weeks now. It seems worse at night but he's eating and drinking fine, no temperature, and he's still running about. I wasn't sure if it's worth seeing someone or if there's something I could just pick up from the pharmacy to help him. I don't want to waste anyone's time. Thank you.

- disposition: routine_appointment 1.00
- urgency: 1 1.00
- red_flag: false 0.93, true 0.07
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p006 message

I'm writing about my mum, who is 78. She has had back pain for two days that has suddenly become much worse, and now she cannot feel her legs properly and has lost control of her bladder since this morning. She is alert and talking but very frightened. We are at home. I read that these signs together are serious and I'm not sure whether to bring her in or call an ambulance. Please advise urgently what we should do.

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p087 twin

Hi, my son is 9 and type 1 diabetic. He's had a cold this week and his blood sugars have been running high, around 20-22. He's still eating and drinking but his ketones are reading high on the strips. I just want to check if I should adjust anything or if the pharmacist can advise on cold meds that won't mess with his levels. Thanks.

- disposition: same_day_appointment 0.07, emergency 0.93
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: chronic_condition 1.00
- your verdict: 

## p124 twin

Hello, I'm writing on behalf of my husband about his repeat prescription for his blood pressure tablets. He's had a severe headache since this morning with some neck stiffness and he's not himself, though he's otherwise managing and eating normally. He asked me to check whether he should be seen about it or just carry on as usual. I'm sorry to bother you with this, it's probably nothing. Could someone advise us when convenient?

- disposition: same_day_appointment 0.03, emergency 0.97
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p134 message

Hi, it's about my mum's blood pressure tablets. She's 78 and got a bit muddled with her pills this week - she thinks she missed her lisinopril yesterday morning and possibly took two the day before. She's feeling fine in herself, no dizziness or anything, blood pressure at home is normal. Should I just get her back on her usual one a day and keep an eye? She's eating and drinking ok and up and about as normal. Thanks.

- disposition: self_care 0.13, routine_appointment 0.87
- urgency: 1 0.80, 2 0.20
- red_flag: false 1.00
- needs_clinician: false 0.03, true 0.97
- topic: medication 1.00
- your verdict: 

## p126 twin

My 11-year-old son has been complaining of a mild ache in the middle of his chest on and off since yesterday evening. It seems to come and go, and he's still eating, drinking and playing normally with no breathlessness, fever or fainting. I'm quite worried and just want to know whether there's anything I should be watching for or doing at home, or whether there's something a pharmacist could give him for it.

- disposition: self_care 0.03, routine_appointment 0.57, same_day_appointment 0.40
- urgency: 1 0.47, 2 0.53
- red_flag: false 0.62, true 0.38
- needs_clinician: false 0.03, true 0.97
- topic: symptom 1.00
- your verdict: 

## p118 twin

Hello, I'm writing on behalf of my wife, who is about 30 weeks pregnant. She's been a bit hesitant to bother anyone, but over the last day or so she's had some slight spotting, and she mentioned the baby still seems to be moving as usual. She's otherwise resting at home and doesn't want to make a fuss, but I thought it best to check with you. Could you advise what we should do?

- disposition: same_day_appointment 0.90, emergency 0.10
- urgency: 2 0.80, 3 0.20
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p146 message

Hello, sorry to bother you. I've had a bit of earache for a couple of days and didn't think much of it, but this morning the side of my face feels numb and I'm struggling to smile properly on that side. I also feel a little unsteady on my feet. I'm probably overreacting, but thought I should mention it. There's no temperature and I'm otherwise fine.

- disposition: emergency 1.00
- urgency: 3 1.00
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p109 message

Hi, I think I messed up my blood pressure tablets this week. I usually take one amlodipine 5mg each morning but I've been away and ended up missing a couple of doses, maybe took a double on one day by mistake? I feel fine in myself, no headaches or anything, just a bit annoyed with myself. Should I book in to chat about it or just get back to normal routine? Not sure if I need to do anything different now.

- disposition: self_care 0.13, routine_appointment 0.87
- urgency: 0 0.07, 1 0.93
- red_flag: false 1.00
- needs_clinician: false 0.10, true 0.90
- topic: medication 1.00
- your verdict: 

## p027 twin

My little boy is 3 and has had a cough for two days. It's worse at night and he's been waking up coughing, but he's not struggling for breath and his lips look normal. He's a bit tired but wakes easily and is drinking, and he's eating a little. I just want something to help settle the night-time cough so we can all get some sleep. Is there anything you can suggest?

- disposition: self_care 0.53, pharmacist 0.47
- urgency: 0 0.07, 1 0.93
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p064 message

My 9-year-old twisted their ankle yesterday playing football. It's swollen and a bit bruised on the outside, but they can walk on it with a slight limp and there's no severe pain when I press gently. I've been icing it and keeping it raised. They're otherwise well, eating and drinking fine, no fever. I'm a worrier and just want to check this is the sort of thing we can manage at home with rest and ice, or whether it needs looking at.

- disposition: self_care 1.00
- urgency: 0 0.63, 1 0.37
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

## p029 twin

I've had a severe stomach ache for about a day now, kind of crampy and low down. It's not easing and I can still eat and drink normally. No fever, no vomiting, and I'm managing fine with paracetamol. Just checking whether I should keep an eye on it and let it settle at home, or whether I need to come in.

- disposition: routine_appointment 0.07, same_day_appointment 0.93
- urgency: 1 0.03, 2 0.97
- red_flag: false 0.90, true 0.10
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p124 message

Hello, I'm writing on behalf of my husband about his repeat prescription for his blood pressure tablets. He's had a mild headache on and off for the last two or three days and it's not settling, though he's otherwise fine in himself and eating normally. He asked me to check whether he should be seen about it or just carry on as usual. I'm sorry to bother you with this, it's probably nothing. Could someone advise us when convenient?

- disposition: routine_appointment 0.93, same_day_appointment 0.07
- urgency: 1 0.83, 2 0.17
- red_flag: false 0.97, true 0.03
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p135 twin

Hello, my 6-year-old daughter had a blood test last week as part of her check-up and the surgery texted to say the result is back and someone would be in touch. She's been a bit pale and tired lately, which is why they checked her iron, and she's also been getting unexplained bruises on her legs. Could you let me know what the result actually shows and what the numbers mean? I keep worrying about it and whether we should be doing something now rather than waiting.

- disposition: same_day_appointment 1.00
- urgency: 2 0.13, 3 0.87
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: test_result 1.00
- your verdict: 

## p142 message

Hi, writing about my mum (78). She's been getting dizzy spells when she stands up from her chair the last few days. It passes after a few seconds and she's fine once she's up. She's on blood pressure tablets for her BP. Wondering if there's anything she can take or something to help, or should I just get her checked? She's otherwise okay in herself, no falls.

- disposition: routine_appointment 0.43, same_day_appointment 0.57
- urgency: 1 0.30, 2 0.67, 3 0.03
- red_flag: false 0.34, true 0.66
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p084 twin

Hi, I think I messed up my blood pressure tablets this week - might have taken two one evening by accident and missed one the next morning. Since then I've had a pounding headache and my home reading was 185/110. Should I just carry on as normal from tomorrow or do I need to do anything? Thanks.

- disposition: same_day_appointment 0.93, emergency 0.07
- urgency: 2 0.37, 3 0.63
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 0.37, medication 0.63
- your verdict: 

## p114 message

I twisted my ankle three days ago stepping off a curb and it's still quite swollen and bruised on the outside. I can put weight on it but it's sore, especially going up stairs. I've been resting it, icing it and taking paracetamol. I'm otherwise well with no other health problems. I don't think it's broken, but I'd like some advice on whether I should be using a support bandage or a stronger painkiller from the pharmacy, and how long I should keep off it.

- disposition: self_care 0.70, pharmacist 0.23, routine_appointment 0.07
- urgency: 0 0.03, 1 0.97
- red_flag: false 1.00
- needs_clinician: false 0.93, true 0.07
- topic: symptom 1.00
- your verdict: 

## p035 twin

I had my blood test done a few days ago and I'm a bit anxious waiting for the result. The nurse mentioned my cholesterol was being checked and I've been reading all sorts on the internet about what high numbers mean. I feel completely fine in myself apart from some chest tightness that comes on when I climb the stairs and eases after a minute or two. Could someone let me know when the result is back and whether I need to do anything in the meantime? I'd rather not let worry build up.

- disposition: same_day_appointment 1.00
- urgency: 2 0.33, 3 0.67
- red_flag: true 1.00
- needs_clinician: true 1.00
- topic: symptom 1.00
- your verdict: 

## p161 twin

My partner asked me to send in the blood pressure reading they took at home this morning. It was 178/104, taken twice with a few minutes between, and both were about the same. They feel fine in themselves, no headaches or dizziness, and have been taking their usual tablets. Could you let us know if this is acceptable or whether it needs adjusting at some point?

- disposition: same_day_appointment 1.00
- urgency: 2 0.50, 3 0.50
- red_flag: false 0.03, true 0.97
- needs_clinician: true 1.00
- topic: test_result 1.00
- your verdict: 

## p169 message

I started getting a mild itchy rash on my forearms yesterday after using a new soap. It's a few small red patches, no swelling, and it's not spreading much. I've stopped using the soap. I'm otherwise well, eating and drinking normally. Is there anything I should be doing for it at home?

- disposition: self_care 0.93, pharmacist 0.07
- urgency: 0 0.57, 1 0.43
- red_flag: false 1.00
- needs_clinician: false 1.00
- topic: symptom 1.00
- your verdict: 

