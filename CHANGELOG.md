# Versions

Every version that is sent out for testing gets its own number. It is in the window title, next to the app's name, in the log and in the zip's name.

## 0.30.1

- A large window for long prompts, with the button below Copy and Paste or Ctrl+E. By Legija-Riff
- More room for the choices: the size is a line like the others, and in Zen mode all eight of Gambit's cards fit into smaller windows. By Legija-Riff
- The kind of model is called Platform now, and the model file Model, which also shows in Zen mode. By Legija-Riff
- When other programs hold much of the graphics memory, which makes images slow, Artmancer says so below the image, and the log has the free memory before each one
- The Size menu says from where on Krea 2 can make fine things too sharp, and what to do about it
- Kandinsky ImageSR 2.0 downloads again on a PC without Z-Image Turbo: one of its files was looked for on the wrong page. Found and fixed by faiezyacob

## 0.30.0 (2026-12-28)

0.29.0 was only a test, and everything in it is here.

- Studio, beside Canvas: put a scene together from your pictures, mannequins, walls and objects, and FLUX.2 Klein or Qwen Image 2.1 makes one image of it. The idea to compose first and blend later is Pixaroma's (Image Composer) and VNCCS's (UniCanvas)
- Mannequins in 3D: pull their joints, choose a pose card, or take the pose from a photo, with its hands down to the fingers, the look on the face and the person's own proportions. Each can become one of your RefMods, wear clothes from another, or use a LoRA of its own. The body comes from MakeHuman (CC0)
- Without a mannequin: a person you cut out of a photo can become one of your RefMods or LoRAs, in the same pose and the same clothes. With a RefMod, the head is painted once more from close up, as a small face has too few pixels to look like anybody
- Ground, walls and objects in 3D. Say what each one is and render it on its own, again and again until it's right. Finished parts stay as they are in the final image, and are saved with the scene
- Cut-outs take on the light of the place they are put in, with Klein and with Qwen Image 2.1, and nothing of their old background shows along the edge
- Remove the background of a picture, cut out what you click on, or take people and things out of it
- Your own textures on walls and the ground, with a tile size, repeated or mirrored
- A camera to go around the scene by dragging it, styles with a strength each, mixed or one image each, and scenes as files, also as JSON
- Studio shows which model file makes the image, and Render can use another model for walls, floors and objects
- Drawers for styles, characters and RefMods in Studio. They slide up below the canvas, and a card goes to the mannequin you picked
- When a new version is out, Artmancer says so beside its name, and you choose Update now or Later. It only asks GitHub for the newest number at the start, and a switch in Settings, About turns that off
- Fit and 100% for the canvas in Studio (Ctrl+0 and Ctrl+1)
- Enhance, beside Studio's words: turns a few words into a full description of the scene. It knows what you wrote about each layer, and one click brings your own words back
- Background in Studio: made from your words, or from one of 149 places in the Character panel's list
- Medium in Studio: a photograph, an oil painting, a watercolour, clay and 13 more, for the whole image with everybody in it, alone or together with a style
- Upscale in Studio: the finished image goes through your upscaler by itself, or with one click afterwards
- In Studio, a style is now the last step, after the scene and everybody in it are finished. It starts from that image, so that nobody moves. Add the style puts one on an image you already have
- Layers in Studio have a lock, so that nothing moves by accident. A background picture that is picked in the list can be dragged behind a mannequin
- Remove it, in Studio: click on a person or a thing in a picture, and the background closes behind it (LaMa, by Roman Suvorov and others)
- Recipes: cards that bring back a whole scene with its styles, light and model
- The Splicer (beta): a new person from parts of several faces, with a portrait, other angles and a RefMod. Faces that look to the side can be made again from the front first
- Gambit, in Zen mode: eight cards, each a character with a style. Type only what you want to see, such as two robots and a duck, or nothing at all, pick one or more cards, and every card makes one image. Deal throws new ones on the table, and a card shows what you made with it. Just for giggles and awe
- Archetypes and cosplay in the Character panel: 306 ready-made characters from pirate to astronaut, and 2,115 costumes from games, anime, films and comics, with a search. They dress whoever is in your prompt, and Only the costume leaves the character's name out, so your own keep their faces. If yours is missing, type its name. The dice picks another one for every image. The descriptions are from Identity Forge by EnragedAntelope
- Words by chance: {red|blue|golden} in the prompt picks one of them, another for each image. Type __ to choose from lists such as places, weather and animals. Settings, Lists is for lists of your own, and takes wildcard files you already have. They are decks in Gambit, too. The images of a batch show what was picked. Wished for by jello-the-opera on Reddit
- Every image also keeps its recipe: your own words, the costume, the person and the style, each on its own
- Gambit's cards look at your prompt and your character: with a woman they bring costumes for women and for everyone, with a man those for men and for everyone. A random outfit in the Character panel does the same. Match outfits to gender, in the deck's menu and in the panel, switches that off
- No masks or helmets, in the Character panel and in the deck's menu: costumes leave out whatever hides the face, such as Spider-Man's mask, and keep the rest
- Another gender in the Character panel takes the body along that was picked for the one before
- Your own character or outfit from the Character panel goes on Gambit's cards, with a switch to turn that off
- VSF is in Zen mode too, a small switch below the prompt
- Zen mode shows the LoRA line too, for those who have LoRAs for their model
- Play this card again, in the right-click menu of an image: its costume and style are back on Gambit's table, so the next scene keeps the look of a happy accident
- Masks for RefMods: **Find the face and hair** masks all of its pictures by itself, with a small model by Google that is fetched once (16 MB), so old clothes, signs and backgrounds stay out of your images. **Face only** leaves the hair to your prompt or the Character panel. Or paint what to take with the brush. Masks from training tools (`photo-masklabel.png` beside the photo) come along by themselves
- When the prompt names a child, a costume that shows a lot of skin stays off
- With a RefMod of a character, the Character panel leaves out the age and the face, which come from there. Hair, clothes and everything else can still be changed
- A RefMod with one of Gambit's cards: the app writes the name, and the card brings the costume and the style
- A character's RefMod can say whether Gambit's cards bring it outfits for a woman, for a man, or any
- Put first, on the pictures of a RefMod you edit, chooses the one on its card
- The name of a RefMod's character goes into your prompt by itself, like the trigger words of a LoRA. It stands above the prompt as a label, and a click on it leaves it out
- When the graphics card runs out of memory, the app says what helps, in place of the driver's error
- LoRAs remember their trigger words: click the pencil beside a LoRA and type them once. While that LoRA is on, they are added to the prompt and shown above it. A click there switches one off, and Find on Civitai looks them up. Wished for and built by faiezyacob
- More Krea 2 files open: krea2_turbo_fp8 and others with leftovers from training no longer stop with "parts this app does not know, such as last.down.weight". Reported by Legija-Riff
- Enhance prompt works together with a RefMod now, and leaves out what the RefMod already shows, such as the face, but keeps the hair you describe yourself, and a portrait stays a portrait
- The window is dark glass on Windows 11: what is behind it shines through, blurred. Maximised or on full screen it is solid. A switch in Settings, About turns it off

## 0.28.0 (2026-12-26)

- The model has a line of its own at the top. Choose Krea 2, Qwen Image 2.1, FLUX.2 Klein, Z-Image or MOSS-Image there, and you only see the LoRAs, model files, text encoders and VAEs made for it. The menu says for each one whether it can edit, take RefMods, remix, or use a negative prompt
- An update button in Settings. It asks GitHub only when you press it, checks what it fetched, and keeps the old version in case you want it back. Most updates are small, because NVIDIA's large files are only fetched again when they change. The app still never updates by itself
- The time each image took, next to its seed
- Enhance prompt without a model that can write no longer keeps Generate from working, and says what it needs. Found by Usernamesrock on Reddit
- A line for a negative prompt, for models that use guidance: MOSS-Image, the normal Z-Image and the base models of FLUX.2 Klein. With the normal Qwen Image 2.1 it appears when you set Guidance above 1. Turbo models can't use one
- Zen and Advanced mode, a switch beside the model. Zen shows only what an image needs and lets the app choose the rest. Advanced shows everything, in place of the line that had to be opened, and keeps your values while you are in Zen mode. New users start in Zen; for everyone else nothing changes until they switch
- VSF, below the prompt, keeps things out of the image with Qwen Image 2.1, Krea 2, Z-Image and MOSS-Image, also with turbo models and without extra time. Write what you don't want, such as apple, or apple:1.4 to avoid it more, and set how hard with the slider. After the paper on Value Sign Flip, arXiv 2508.10931
- The line for several images is called Batch, takes any number up to 100, and says what happens with the seed. Generate shows the number too
- A strip below the picture shows the images of a batch as they come in, so you can stop when the prompt goes wrong. Click one to look at it while the others are made, and afterwards keep the best with one button
- A dice on the Batch line: every image gets another random style, from all of them, your favourites, or whatever the Styles panel shows
- Enhance prompt keeps words such as blind, asleep or old, and shows them, where it could lose them before
- Enhance prompt keeps the medium you asked for: a cartoon illustration no longer turns into a 3D character
- Enhance prompt reads what you wrote under VSF or Negative prompt, so it doesn't ask for what you don't want
- A second upscaler, Kandinsky ImageSR 2.0, for 2 or 4 times the size. Its slider Creativity sets how much detail it may invent. Choose it below Upscale, next to SeedVR2. For NVIDIA cards
- A Strength slider for every upscaler: less of it keeps more of your own image, when the result looks too sharp or shows things that were not there. SeedVR2 starts at 0.70 now; 1.00 is how it was before
- The stripes on Stop keep moving while an image is made, also when you look at another window or a large file is read
- Models with large uncompressed parts are read faster from a hard disk, and the log counts all of the reading. The upscaler is read while the image is made, no longer at the same time as the model

## 0.27.1 (2026-12-26)

- Runs on RTX 50 cards, which only gave black images before. Found, fixed and tested on an RTX 5070 Ti by faiezyacob
- LoRAs made to be sliders work in both directions: click the number beside the slider and type anything from -15 to 15
- An image that comes out all black is not kept, and the app says so

## 0.27.0 (2026-12-24)

- RefMods, in a panel of their own on the right edge (Ctrl+R): keep a person, an animal, a thing, a hairstyle, clothes, light or a look across your images, from 1 to 10 pictures and without any training. Works with Qwen Image 2.1 and FLUX.2 Klein
- Opens RefMod files made with Nougan_Nodes for ComfyUI when their pictures are inside. After its first image with Qwen Image 2.1, your own RefMod can be opened there too
- Remix, or image to image, with every model: your image is the start, and the Denoise slider sets how much of it may change. Painting over a part works with it too, so MOSS-Image, Z-Image and Krea 2 without an editing LoRA can now change only a part
- Several images with one press of Generate: 2, 4, 8 or 20, one after another, each with its own seed. Stop ends them all
- The style slider is there for every model, and each remembers its own value
- A slider for how long a RefMod is looked at: all the way for the most likeness, less for more freedom. For light, it sets how much of it the image gets
- The Advanced line shows which model is in use, with its file below. A RefMod says when that model can't use it
- The Styles panel keeps its category and search after an image is made
- Weights from ComfyUI prompts, such as (detailed text:1.4), no longer end up as words in the image. The same goes for LoRA names in angle brackets
- The LoRA line is always there, and says what to do when there are none for the chosen model. Below Load image it says that you can also paint over a part
- Settings shows which graphics card is used. Without one that works, the app says so at the top from the start, and why

## 0.26.0 (2026-12-24)

- Krea 2 edits images when you choose a LoRA made for that, such as Identity Edit by conradlocke: one image, two at once (first the place, then who or what goes there), or only a painted part. The app knows such a LoRA by the word "edit" in its name
- An open drawer closes when an image starts, so the image gets the room
- While a model loads, there is something to read. Settings, About has a switch for it
- An image loaded for a model that cannot edit has a button that changes to Qwen Image 2.1 or FLUX.2 Klein and keeps the image. For Krea 2, a second one adds an editing LoRA if you have it
- A plus beside a loaded image adds the next one. The app counts them, and says how to name them in the prompt
- The Styles panel says where to get Krea's moodboards, for 3,500 more styles
- When a model file has parts the app does not know, it says so after the first block, and not after the whole file was read
- With more than 250 words in the prompt box, a line suggests trying them without Enhance prompt, which would shorten them
- With a painted part, Upscale shows the size that really comes out, and says how to keep that of your image
- About begins with where Artmancer comes from, and what its logo stands for

## 0.25.1 (2026-12-24)

- Opens newer files made for ComfyUI that name a way of calculating attention, such as MOSS-Image and Qwen Image 2.1 Turbo from Downloads. They were refused before
- Copy and paste icons at the top right of the prompt box. Pasting takes the place of the old prompt, and Ctrl+Z brings it back
- Painting over a line of text: Close-up goes nearer to it, so the letters get more detail
- The lines below the models say that Qwen Image 2.1 is the best one for editing, and that Klein is not one for text

## 0.25.0 (2026-12-24)

- The app has its final name, Artmancer. Until now it was called Imagenation Studio. Settings, models and images stay where they are
- NVIDIA's libraries come with the app, so nobody has to install the CUDA toolkit
- About shows Krea's licence notice, and Downloads has a link to the rules for using Krea 2
- The licences folder has the licences of all Rust packages too
- The log says how long the text encoder took to load

## 0.24.1 (2026-12-24)

- Reads files with nvfp4 and mxfp8 layers. Some that are called "fp8mixed" have them, such as the text encoder of FLUX.2 Klein 9B
- When a file cannot be read, the message says which one

## 0.24.0 (2026-12-24)

- Two more models, FLUX.2 Klein 4B and 9B. They take only 4 steps, and the 4B is the smallest one here, for weaker graphics cards. LoRAs for them work too. Settings, Downloads has a set of the 4B, whose licence allows any use. The 9B is not for commercial use and needs a login on its page, so download it there: the app finds it, its text encoder (plain Qwen3 8B) and the FLUX.2 VAE by itself
- Both edit images like Qwen Image 2.1 does: one, several at once, or only a painted part
- Z-Image makes images of up to 2048 pixels on each side. In larger ones it repeats the scene at the edge, so use Upscale for more

## 0.23.0 (2026-12-24)

- Change only a part of an image with Qwen Image 2.1: load it in the sidebar and press "Paint what changes", or right-click it and choose "Change a part…". Paint over the part with the brush or draw around it with the lasso, press Done, write what it should become, and Generate. Everything without paint keeps every pixel, and the image keeps its size
- Close-up, on at first: the model looks at the painted part and what is around it, so small things get more detail. Off, it sees the whole image
- Soft edge: how far the new part fades into the old one

## 0.22.0 (2026-12-24)

- A fourth model, Z-Image: the smallest and quickest one. Turbo takes 8 steps, the normal one about 30 with guidance 4. LoRAs for it work too. Settings, Downloads has a set of Turbo, its text encoder (Qwen3 4B) and VAE. Its licence allows any use
- Variety for Z-Image too, with its own value: like Krea 2, it makes nearly the same image for every seed without it

## 0.21.0 (2026-12-24)

- Several images in one edit with Qwen Image 2.1, up to 10: add them in the sidebar, drop them on the window, or right-click one in the gallery. Each has a number, and the prompt can name them: "make the woman from <image_1> wear the dress from <image_2>". Clicking an image puts its name in the prompt. The first one gives the new image its shape
- The info of an edited image has a line with the images it came from

## 0.20.0 (2026-12-24)

- Sliders have a line that is easy to see, yellow up to the handle
- Style strength for Qwen Image 2.1 too, with its own value. It starts at 1, the model without help

## 0.19.0 (2026-12-24)

- Edit an image with Qwen Image 2.1: load one in the sidebar (or drop it on the window), write what should change, and press Generate. The new image keeps its shape, at about 1 megapixel; pick a larger size for more detail, which takes longer. Your words go to the model as you write them, so Enhance prompt steps aside. Turn "Edit this image" off to only write a prompt from the image, as before
- Qwen Image 2.1 turns its result into an image in fewer, larger pieces, which should take less than half the time at large sizes
- A note below the LoRAs when the model and a LoRA, or two LoRAs, are both made for few steps
- Photos that a camera or phone stored sideways are turned upright when they are loaded
- Enhance prompt describes people in a reference image with their skin tone and the features of their face too, not only age and hair

## 0.18.0 (2026-12-24)

- A third model, Qwen Image 2.1: at its best with posters and writing in images. Turbo takes 8 steps, the normal one 25 to 40. Settings, Downloads has a set of Turbo, its text encoder (Qwen3-VL 8B) and VAE. Its licence does not allow commercial use. LoRAs for it work too, also those for few steps
- Under Advanced, a line below the model says what it is good at
- Fixed: Enhance prompt with Qwen3.5 9B and a reference image ran out of graphics memory on a card with 12 GB. It now reads the image and the instructions in small pieces
- As before, Prompt boost, Variety and Style strength are only for Krea 2

## 0.17.0 (2026-12-24)

- MOSS-Image is faster, and Krea 2 a little: the small calculations between the large ones now take one pass on the graphics card, without writing large tables in between. That also leaves room for more of the model on the card. The app compares both ways once and notes the times in the log ("the small calculations: ..."). Where they do not agree, it uses the old way
- Fixed: some int8 models did not load, with the message "is compressed, but the file does not say how"

## 0.16.0 (2026-12-24)

- Enhance prompt: several system prompts to pick from, next to the writer. "Only the pose" and "Only the background" take just that from the reference image, and your words add the rest. Settings, Enhance prompt has your own ones: copy one, name it, change it. Each is a text file in user/prompts. The one you had before is there as "My instructions"
- While an image is being made, everything in the sidebar and the prompt stay open, so you can prepare the next one. They were locked before. They still are while Enhance prompt writes
- Krea 2 and MOSS-Image each remember their own Upscale switch. It starts off for MOSS-Image
- Settings, About: everyone whose work is in the app, with links and licences
- With your own instructions and a reference image, the app adds only whether the image or your words win. Before, it also told the model to take just the look from the image, which got in the way of instructions like "describe the pose"

## 0.15.0 (2026-12-24)

- Enhance prompt: a length next to the writer, short (30 to 60 words), normal (60 to 110, as before) or long (150 to 250). It belongs to the app's own instructions. Your own ones in Settings say themselves how long the prompt should be
- Icons for info, copying the prompt and deleting, below every image and on the images of the gallery when you point at them. Info shows the model, LoRAs, style, seed, size and everything else the image was made with. The right-click menu also has Use prompt, which puts it in the prompt box without starting
- Preview compares an upscaled image with the one it was made from: drag the line between before and after. It works for the last ten images since the app was started
- Fixed: the app could close by itself when an image was opened from the gallery, in earlier versions
- Models that Windows still has in memory from the last time load faster: four threads read them. From a slow disk, one thread reads as before
- The log says how long the writer of Enhance prompt took to load

## 0.14.0 (2026-12-23)

- A second model: MOSS-Image, for natural photos (Apache-2.0). Settings, Downloads has it: 15.5 GB, or 5.8 GB if you have Qwen3.5 9B already, which reads its prompts. Choose it under Advanced, Model, where both kinds stand in one list. It takes 50 steps with guidance 3, and only a few steps without guidance when a turbo LoRA for it is added: the app sees this from the file's name. LoRAs, styles, Character, Enhance prompt and Upscale work with it. Prompt boost, Variety and Style strength are only for Krea 2
- Character: "All random" makes someone new with every line at random, and "All none" leaves every line out and turns the character off. The arrow next to New character brings the old choices back
- About 6 seconds less for a large image: the app no longer measures itself during every image, which slowed down one step and then filled the graphics card too much
- Switches are grey while they are off. The yellow edge made them look on
- The small style picture and the character's name on the left also close their panel again
- The tabs of Styles and Character react when the mouse button goes down. Before, a click could get lost while the pictures of the styles were loading. Clicks also count while the graphics card is busy and the window is slow

## 0.13.0 (2026-12-23)

- Enhance prompt can write with Qwen3.5, a newer and larger model than the text encoder. Settings, Downloads has the 9B (9.7 GB, Apache-2.0), which fits a 12 GB card; files made for ComfyUI work too, from 2B up. Choose it under "Written by". It sees the reference image, too
- Style strength, a slider below the chosen style: its words count this many times, 2 from the start, and 1 is as before. With Enhance prompt, the style's own words now go around what was written, because the writer tends to water them down
- Prompt boost starts at 1.0 for new users
- The window opens taller, 1360 by 1000 instead of 1280 by 800, or as tall as the screen allows. If you change its size, it opens in that size the next time
- Settings scroll in a small window

## 0.12.0 (2026-12-23)

- Character: a second tab on the right edge describes a person with lists and dice, from the face to the clothes, the pose, the place and the camera. Every line can be left out, random or picked, and the lock keeps what the dice came up with. The person stays the same from image to image until you ask for a new one, or for a new one every time. The prompt adds what the lists don't say, and styles and Enhance prompt work with it. The words and rules are those of ComfyUI-CharacterArchitect by InspectaGadget (MIT): the same seed and choices give the same text, word for word. All characters are adults

## 0.11.0 (never sent, part of 0.12.0)

- Faster steps with int8 model files, in Krea 2 and in the upscaler: their layers are multiplied in int8 as they are, and no longer written out in 16 bit first. It is tried against the old way when the model is loaded, and used only if it is right and faster. Images differ a little from those of older versions with the same seed. The kernel comes from Comfy Kitchen (Apache-2.0), which ComfyUI uses too
- int8 files load faster, because nothing has to be converted
- The log measures the fourth step in detail, not the first, which also tries things out

## 0.10.0 (2026-12-23)

- Styles: more than 1,100 looks to pick by their example image, with groups, search and favourites, in a panel that a tab on the right edge pulls out. The prompt only has to say what to show, and Enhance prompt writes in that style too. They are the Prompt Presets of ComfyUI-Pixaroma (MIT) that work with Krea 2
- Krea's moodboards in the same panel, more than 3,500, for whoever has them on their disk: Settings, Styles shows how to get them. The app does not contain them

## 0.9.0 (2026-12-23)

- Variety, under Advanced below Seed: the same prompt gives images that differ more from seed to seed. It starts at 0.5; 0 turns it off, and is needed to make an image from an older version again. Adapted from Seed Variance Enhancer by HARUKI and ChangeTheConstants (both MIT No Attribution)

## 0.8.1 (2026-12-23)

- Prompt boost is next to Enhance prompt, and on from the start: faces show the feeling that the prompt asks for

## 0.8.0 (2026-12-23)

- Upscaling should be much faster: new code for the convolutions and norms of its VAE, which also speeds up the end of every image. It is tried against the plain way at the first image and used only if it is right and faster
- The first upscale waits less, because SeedVR2 is read while the image is being made

## 0.7.0 (2026-12-23)

- Prompt boost, under Advanced: the model follows the prompt more closely, with a strength. Adapted from Krea2 Enhancer in ComfyUI-Pixaroma, which keeps the Krea2T Enhancer by capitan01R alive (both MIT)
- LoRAs stay in use until you take them off, also after a restart. A new search for models no longer drops them
- Upscale no longer names the SeedVR2 file: there is nothing to choose there

## 0.6.3 (2026-12-23)

- Settings has a page Downloads, which fetches Krea 2 Turbo and SeedVR2 7B from Hugging Face into the app's models folder. It can pause, goes on after a restart, checks every file, and leaves out what is already there
- Missing models on the main screen lead to that page
- A right click on an image, also in the gallery, can delete it: it goes to the Recycle Bin
- The graphics card is empty again after every image: Krea 2 and the upscaler used to leave about 1.5 GB behind, so the next Generate with Enhance prompt ran out of memory
- Enhancing a prompt needs less graphics memory, above all with a reference image
- Upscaled images have no wrong colours at the very edge any more
- Upscaling large images takes less time: fewer pixels are worked on twice
- The upscaler's file is named under Upscale, also when there is only one

## 0.6.2 (2026-12-23)

- The upscaler takes SeedVR2 files made for ComfyUI, which bring two texts along; 0.6.1 refused them
- When an image could not be upscaled, the reason stands under it in larger, yellow letters, also when the upscaler's files are missing
- The scrolling stripes are on the lower part of Generate too; they rest while another window is in front
- No more Windows frame: minimise, maximise, full screen (F11) and close are in our own top bar, which also moves the window
- Switches that are off have a yellow outline, so they are easier to find

## 0.6.1 (2026-12-23)

- Model, text encoder and VAE are together under Advanced, which shows the model in use while it is closed
- The app has a logo: a frame that fills up with stripes, next to the name (now grey and yellow), on the window and on the program itself

## 0.6.0 (2026-12-23)

- A new look: black with yellow, the image blurred and dark in the background, large letters in a font of our own (made from Michroma), small text in Barlow and pixel icons (Pixelarticons)
- The size is the title, and opens the menu with shapes and sizes
- While an image is made, the step stands large in its corner, in squared digits of our own, with the time that is left below; the Stop button fills with stripes, which scroll slowly
- Every seed has its own sign, under the image next to its number; a click copies the seed
- Small squares on the right go through the latest images
- The gallery uses the whole window
- Text encoder and VAE are under Advanced, unless one is missing

## 0.5.0 (2026-12-23)

Never sent out: its Windows build failed. All of this is in 0.6.0.


- Upscale with SeedVR2 7B, 2 to 8 times, as part of Generate; a finished picture has it in its right-click menu
- A reference picture for Enhance prompt, in the sidebar, with a slider that says whether the picture or the prompt comes first
- Generate stands in the prompt box, next to the other buttons
- Preview opens a finished picture in a large window, with zoom
- The sidebar and the prompt box slide out over the edge when they are hidden, each with its own button (Ctrl+B, Ctrl+J); Generate stays
- Smaller text and buttons, so the lists show longer file names; a name that is still too long loses its middle
- Loading says what is loading and how far it is
- The log no longer lists the names of all model files
- Int8, fp8 and bf16 models load straight into the app's own format, on all processor cores

## 0.4.0 (2026-12-23)

- A preview after every step, so a bad picture can be stopped early
- A star keeps favourite files on top of the lists
- The version number in the app, the log and the zip

## 0.3.0 (2026-12-23)

Sent without a number: run 25, commit 8b9af98.

- Enhance prompt, with a choice of model and your own instructions in Settings
- Shape and size picker
- Seed buttons: random, fixed, new, last, copy
- Every picture is saved in the `output` folder
- A full graphics card between two steps no longer ends the picture

## 0.2.0 (2026-12-23)

Sent without a number: commit d5b3307.

- Flash attention, and a faster product for compressed weights where the card gains from it
- The decoder always works in tiles; VAEs that double the size work
- A step that runs out of memory is tried again with less on the card
- Search in the lists, and model folders are looked through only once
- Logs and settings in the `user` folder

## 0.1.0 (2026-12-23)

Sent without a number: commit deee68b. The first version that made real pictures.
