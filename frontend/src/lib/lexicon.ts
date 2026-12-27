/**
 * Common English words for word suggestions, roughly most-frequent first (hand-compiled for this
 * project; the order is approximate). Kept small on purpose: suggestions only ever offer a word,
 * never change the text, and a short list keeps rare words from crowding out the likely ones.
 */
const WORDS = `
the of and to in is you that it he was for on are as with his they at be this have from or one had by
but not what all were we when your can said there use an each which she do how their if will up other
about out many then them these so some her would make like him into time has look two more write go see
number no way could people my than first water been call who oil its now find long down day did get come
made may part over new sound take only little work know place year live me back give most very after
thing our just name good sentence man think say great where help through much before line right too mean
old any same tell boy follow came want show also around form three small set put end does another well
large must big even such because turn here why ask went men read need land different home us move try
kind hand picture again change off play spell air away animal house point page letter mother answer found
study still learn should world high every near add food between own below country plant last school father
keep tree never start city earth eye light thought head under story saw left few while along might close
something seem next hard open example begin life always those both paper together got group often run
important until children side feet car mile night walk white sea began grow took river four carry state
once book hear stop without second later miss idea enough eat face watch far really almost let above girl
sometimes mountain cut young talk soon list song being leave family it's hello hi hey yes thanks thank
please sorry okay ok bye goodbye love friend friends morning evening today tomorrow yesterday week month
name nice meet sign language deaf hearing learning teacher student class word words letters alphabet
happy sad tired hungry thirsty sick fine bad better best worse doctor hospital help emergency phone call
mom dad sister brother baby son daughter wife husband aunt uncle grandma grandpa cousin people person
water milk tea coffee juice bread rice egg fish meat chicken apple orange banana cake pizza lunch dinner
breakfast drink cook kitchen table chair bed room door window bathroom toilet shower clean wash dirty
money pay buy sell shop store market price cost cheap free open closed time hour minute clock late early
now soon wait slow fast stop go come here there where when what who why how which yes no maybe not
work job office meeting busy finish ready done again more less same different easy hard true false
red blue green yellow black white pink purple brown gray color hot cold warm cool rain snow sun wind
monday tuesday wednesday thursday friday saturday sunday weekend holiday birthday party gift christmas
one two three four five six seven eight nine ten eleven twelve hundred thousand first last next
dog cat bird horse cow pig sheep lion tiger bear monkey rabbit mouse duck frog snake
bus train plane bike taxi road street station airport ticket map left right straight near far
music movie game ball sport football cricket tennis swim dance sing draw paint photo video
computer internet email message text app online screen video camera
city town village country india america england london delhi mumbai new york
happy birthday good morning good night see you later how are you i am fine what is your name my name is
i am he she it we they me him her us them my your his its our their mine yours
like love want need have know think feel see hear look watch listen understand remember forget
can could will would should must may might shall do does did done am is are was were be been
big small tall short long old young new good bad nice beautiful pretty ugly strong weak rich poor
yes please thank sorry excuse welcome congratulations
`;

export const LEXICON: string[] = [...new Set(WORDS.split(/\s+/).map((w) => w.toUpperCase().replace(/[^A-Z]/g, "")).filter((w) => w.length >= 2))];
