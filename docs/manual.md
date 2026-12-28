# How to use Artmancer

Everything the app can do, from the first start to fixing problems. You need only the first two sections to make an image. The rest is there for when you want more.

- [First start](#first-start)
- [Your first image](#your-first-image)
- [The screen](#the-screen)
- [Which model for what](#which-model-for-what)
- [Shape and size](#shape-and-size)
- [Better prompts](#better-prompts)
- [Styles](#styles)
- [Characters](#characters)
- [Gambit: cards for days without an idea](#gambit)
- [Words by chance](#words-by-chance)
- [RefMods: your own characters and looks](#refmods)
  - [Masks: only what counts](#masks-only-what-counts)
- [LoRAs](#loras)
- [Editing an image](#editing-an-image)
- [Combining several images](#combining-several-images)
- [Changing only a part](#changing-only-a-part)
- [Studio: build a scene](#studio-build-a-scene)
  - [Recipes](#recipes)
  - [Splicer: a new face (beta)](#splicer-a-new-face-beta)
- [Upscaling](#upscaling)
- [Several images at once](#several-images-at-once)
- [Gallery and saved images](#gallery-and-saved-images)
- [Advanced mode: steps, guidance, seed, variety](#advanced)
- [Keyboard](#keyboard)
- [Where everything is, and updating](#where-everything-is-and-updating)
- [If something goes wrong](#if-something-goes-wrong)

Hold the pointer still over any button in the app and it tells you what it does.

## First start

You need Windows 10 or 11 and an NVIDIA card, RTX 30 series or newer, with a recent driver. RTX 50 cards need version 0.27.1 or newer.

1. Get the zip from the [Releases page](https://github.com/0velia/artmancer/releases) and unzip **all** of it into one folder. The program needs the files beside it.
2. Start `Artmancer.exe`. If Windows warns about an unknown publisher, choose **More info**, then **Run anyway**.
3. Give it a model. Artmancer comes without any, so there are two ways:

**You have no models yet.** Click the Settings button at the top right, then **Downloads**, and pick one. If you don't know which, take Krea 2 Turbo, or FLUX.2 Klein 4B if your card is on the weaker side. You can pause a download and continue it later, even after closing the app.

<img src="pictures/manual/downloads.jpg" width="600" alt="Settings, Downloads: each model with its size, its licence and a button to download it">

**You have models already, for example for ComfyUI.** Click Settings, then **Folders**, and choose your models folder. One folder is enough when all your models are in it. Artmancer finds out by itself what each file is. It only reads your folders and never moves or changes anything in them. Files have to be `.safetensors`.

If you add files while the app is open, click **Look again** in Settings, Folders.

## Your first image

1. Type what you want to see in the box at the lower left. Plain sentences work best: who or what, where, the light, and what kind of image.
2. Press **Generate**, or Ctrl+Enter.

The first image takes longer, because the model has to be read from your disk. While it works, the image appears step by step, and the same button stops it.

Not happy with it? Press Generate again. You get another image from the same words.

## The screen

![The main window with ten numbers on it](pictures/manual/overview.jpg)

1. **Prompt.** What you want to see. The two buttons beside it copy it, or paste something in its place.
2. **Generate**, and Stop while an image is being made.
3. **Shape and size.** Click it to choose others.
4. **Choices.** The model, LoRAs, Upscale, how many images, and a reference image. A style, a character or a RefMod shows up here too, once you pick one. You can leave all of them alone.
5. **Zen or Advanced.** Zen shows only what an image needs. Advanced adds model files, steps, seed and more, as in this picture.
6. **Enhance prompt.** Turns a few words into a full description.
7. **Below the image:** its seed, then info, copy the prompt, delete, preview and save. A right-click on the image shows more.
8. **Styles, Character and RefMods.** Each tab pulls out a panel.
9. **Gallery and Settings.** The two buttons at the top left hide the choices and the prompt, for more room.
10. **Your latest images.** Click a square to go back to one.

## Which model for what

Choose it in the **Model** line at the top. It offers the ones you have files for, and says for each whether it can edit, take RefMods, remix, or use a negative prompt. LoRAs, text encoders and VAEs follow by themselves, so you only see what fits. If you have several files of the same model, choose one in **Advanced** mode under **Model file**. That list has a search box, and a star keeps your favourites on top.

| Model | Good for | Edits images |
|---|---|---|
| Krea 2 Turbo | Most things, best at people | With an editing LoRA |
| Qwen Image 2.1 | Editing, posters, writing in images | Yes, the best one here |
| Z-Image Turbo | Quick, natural photos | No, but [remixes](#remixing-an-image) |
| FLUX.2 Klein 4B | Weaker graphics cards | Simple edits |
| FLUX.2 Klein 9B | Quick images, better than the 4B | Simple edits |
| MOSS-Image | Photos that look like snapshots | No, but [remixes](#remixing-an-image) |

**Each model needs three files:** the image model, a text encoder and a VAE. The Downloads page brings all three. If you collect files by yourself, these belong together:

| Model | Text encoder | VAE |
|---|---|---|
| Krea 2 | Qwen3-VL 4B | Qwen Image VAE |
| Qwen Image 2.1 | Qwen3-VL 8B | Qwen Image 2.1 VAE |
| Z-Image | Qwen3 4B | FLUX.1 VAE, often called `ae` |
| FLUX.2 Klein 4B | Qwen3 4B | FLUX.2 VAE |
| FLUX.2 Klein 9B | Qwen3 8B | FLUX.2 VAE |
| MOSS-Image | Qwen3.5 9B | FLUX.2 VAE |

"Qwen3" and "Qwen3-VL" are different models, and one can't stand in for the other. FLUX.2 Klein 9B is not on the Downloads page, because its makers want you to sign in and accept their licence first.

Each model has its own licence. Some are not for commercial use, so look before you sell anything you make.

## Shape and size

<img src="pictures/manual/sizes.jpg" width="420" alt="The menu with nine shapes, five sizes and two fields for a custom size">

Click the large yellow size. Pick a shape first, then a size below it. Small sizes are the quickest, so they are good for trying out a prompt. **Custom** takes any width and height from 512 to 2720, up to about 4 megapixels, and rounds them to what the models can make.

Z-Image goes up to 2048 on its longer side. For anything larger, use [Upscale](#upscaling).

## Better prompts

Switch on **Enhance prompt** and a language model on your own PC turns your few words into a full description, before the image is made.

- **Write now** writes only the prompt, so you can read and change it first.
- The arrow beside it brings your own words back.
- **Short, Normal, Long** choose how much it writes.
- If your prompt is long and detailed already, try it without Enhance prompt as well. It may be better as it is.

**From a picture.** Load an image under **Reference**, or drop one on the window, and Enhance prompt describes it for you. Choose **Describe** below the picture for this. The slide beside the picture decides which counts more: the image, or your own words. With **Only the pose** or **Only the background**, in the same menu as Short and Long, it takes just that from the picture.

**Prompts made for ComfyUI** often have weights in them, such as `(detailed text:1.4)`. No model here knows those, so the app takes the brackets and numbers out and leaves the words. The same goes for `<lora:name:0.8>`.

**Your own instructions.** Settings, **Enhance prompt** shows what the language model is told. Click **Copy and change** to write your own version.

**Prompt boost** is there with Krea 2. It makes the image follow your prompt more closely, down to small details. 1 is the usual strength, and higher values can look overdone.

## Styles

![The Styles panel, with a fox in many different styles](pictures/manual/styles.jpg)

Pull out **Styles** on the right edge, or press Ctrl+L. There are over 1,100, each with an example. Click one to use it, and click it again to take it off. The star keeps a style in **Your favourites**, and the search box finds one by its name.

The style is added around your prompt, so write only what should be in the image. A slider sets how much the style counts, for each model on its own. At 1 its words count like all others, which is often enough. If the style hardly shows, try 2 or 3. Very high values can change what the image shows.

### More styles: Krea's moodboards

There are more than 3,500 further looks, made by Krea and its users. They aren't part of Artmancer, so you get them yourself, once:

1. Open the page of [ComfyUI Krea Moodboards Local](https://github.com/ANe5s/ComfyUI-Krea-Moodboards-Local) by ANe5s. Click **Code**, then **Download ZIP**, and unpack it. You don't need ComfyUI for this. If you already have it as a ComfyUI node, skip this step.
2. In Artmancer, open Settings, **Styles**, and choose that folder.

They then show up in the Styles panel, in the list at its top.

## Characters

![The Character panel, with lists for the person, face, hair, clothes and more](pictures/manual/character.jpg)

Pull out **Character** on the right edge, or press Ctrl+K. It describes a person for you.

- **New character** throws the dice.
- Open a group, such as Hair, to choose something yourself. The lock keeps a line as it is, and the arrows make it random again. Anything can be left out.
- **A new one for every image** gives you someone else each time. Off, you keep the same description.
- Your own prompt goes in too. Use it for what the lists don't have, such as what the person is doing.

The text at the bottom shows what the model will read. The same description gives you a similar person, not exactly the same face each time. For that, use a [RefMod](#refmods).

### Archetypes and cosplay

At the top of the Character panel are two lists for ready-made looks:

- **Archetype** is a whole character with clothes and props: a pirate, a wizard, a chef.
- **Cosplay** is the costume of a known character. Search by name, game or series. If yours isn't there, type its name and choose Use. The characters belong to their owners, and Artmancer has nothing to do with them.

They dress whoever is in your prompt. "Two robots and a duck" with the pirate gives you two robots and a duck dressed as pirates. With an empty prompt you get the character itself, unless a RefMod or a loaded image is there to dress.

**Only the costume** is on from the start. It takes the clothes and props without naming who they belong to, so your own character, a RefMod or a loaded image keeps its look. Switch it off, and they turn into that character. It works for Gambit's cards, too.

**No masks or helmets** keeps the face in sight, which is what you want with a RefMod. Costumes then leave out masks, helmets and the heads of animals, and keep the rest: Spider-Man's suit without his mask. A mask that hangs at the neck stays. Where one is left out, the character's name goes too, or the model would bring the mask back. The same switch is in the deck's menu of Gambit.

The dice picks another one for every image, and the lock keeps the one you have.

## Gambit

*Just for giggles and awe.* Gambit is below the choices in Zen mode, for days without an idea:

1. Type only what you want to see, or nothing at all.
2. Click the cards you like. Each one is a character with a style.
3. Press Generate. Every card makes one image, and then shows it.

<img src="pictures/manual/gambit-dummy.jpg" width="480" alt="A crash test dummy in a blue jacket, white shirt and jeans runs towards us on a foggy highway at night, with orange lights behind it">

*Typed: `crash test dummy running in the middle of the highway`. The card added a 1950s Greaser and the style Cinematic Liminal Melancholy. Made with the Krea 2 model `kroma-v0.3.1-turbo`, in 8 steps. For another pose on every card, write `crash test dummy __actions__ in the middle of the highway`*

The same dummy with two other cards, and nearly the same few words, `white faceless crash test dummy, sitting, inside a car dealer interior`:

<img src="pictures/manual/gambit-tuxedo.jpg" width="400" alt="A white faceless dummy in a dark tuxedo with a bow tie sits among large smooth shapes in pink, coral and teal"> <img src="pictures/manual/gambit-golden.jpg" width="400" alt="A white faceless dummy in a cream suit with velvet lapels, a cravat and a rose sits under a golden sky with floating blocks">

*Left: Classic Hollywood Leading Man in Dusty Pastel 3D. Right: Victorian Dandy in Oneiric Geometric Surrealism. A card's style can be stronger than the place you typed: the car dealer is gone.*

**Your own character on the cards.** Choose an archetype, a cosplay or a character in the Character panel, and a switch **Use my character** or **Use my outfit** appears above the cards. On, every card uses your choice and brings what you left open: the style, and a costume if you chose no clothes. Off, the cards decide everything. A RefMod always wears what the card brings.

**Outfits matched by gender.** When your prompt says who is in it, such as `a woman`, `he` or `Ada Wong`, or when you described a character, the cards on the table change to costumes made for them or for everyone. Two robots and a duck may wear anything. For a RefMod, choose **Woman's** or **Man's** under **Outfits from Gambit's cards** when you make it, or later with the pencil on its card. For a woman in a groom's suit, switch off **Match outfits to gender** in the deck's menu. A random archetype or cosplay in the **Character** panel follows the same rule, with the same switch below it.

**A look you want to keep?** Right-click an image and choose **Play this card again**. Its costume and style are back on the table, picked and ready, and so is your own character if there was one. The pose, the place and the camera don't come back, so the look stays and the scene is new. Type what happens next, or leave the box empty. If your scene doesn't show up, look at the card's style: one with a background of its own, such as pure black, can swallow it. Take a card with another style. This works for every image from 0.30.0 on that was made with a style and a costume or character.

**Deal** throws eight new cards. The menu beside "Pick one or more from" changes the deck: only archetypes, only cosplay, or one of your own lists. The styles come from what the Styles panel shows, so choose your favourites there to play with only those.

## Words by chance

- `a {red|blue|golden} dragon` picks one of the words, and another one for each image of a batch.
- `{2$$fog|rain|snow}` picks two of them, and `{1-3$$...}` one to three.
- `a cat in __places__` picks a line from a list. Type `__` and a menu shows all lists.

**Settings, Lists** has the lists that come with Artmancer and is the place for your own: one idea per line. Wildcard files from elsewhere (.txt) work as they are.

## RefMods

![The RefMods panel: a wall of cards, each with a picture, a name and how many pictures are in it](pictures/manual/refmods.jpg)

A RefMod keeps the same person, animal, thing, hairstyle, outfit, light or look across your images. It is a small collection of reference pictures in one file, with nothing to train, and it is ready at once. The idea and the file format come from [Nougan_Nodes](https://github.com/Winnougan/Nougan_Nodes) by Winnougan. If it's a real person, ask them first.

RefMods work with **Qwen Image 2.1** and **FLUX.2 Klein**. With another model, the app offers to change.

**Make one**

1. Pull out **RefMods** on the right edge, or press Ctrl+R, and click **New RefMod**.
2. Choose 1 to 10 pictures. You can also drop them on the open panel.
3. Give it a name, choose what it's for, **Character**, **Hairstyle**, **Clothing**, **Light** or **Style**, and click **Save**.

**Use one**

1. Click its card. A second click takes it off again.
2. Write your prompt. **A character's name must be in your prompt.** The app writes it at the start by itself: it stands above your prompt as a yellow label, and `eats noodles at a street stall` is enough. To have it elsewhere, type it: `a storm behind Old Knight`. For a hairstyle or clothes, say who has them: `a woman reading on a train`. For light or a style, write only what the image should show.
3. Press Generate.

- **Without the name, somebody else can appear.** The model then reads "a woman" and may draw any woman. So leave its label on. A click on the label switches it off, for the rare case where you want that. This counts for every model.
- **Give a character a name that nobody else has,** such as `Br4m` in place of `Bram`. The models already know many names and words from their training. With a known one, they may draw what they know instead of your pictures. A digit in place of a letter is enough. To rename a RefMod, use the pencil on its card.
- **In Gambit too.** The app writes the name there as well.
- **The slider** sets how long the RefMod is looked at while the image is made. 1 is until the end, and right for most. At 0.8, the last part of the way follows only your prompt, which gives more freedom. Below 0.7, little of the RefMod is left.
- **Good pictures matter most:** 5 good ones are better than 10 bad ones. Take sharp ones of about 1000 × 1000 pixels or more, where the face is easy to see. The app marks those that are small.
- **Three angles make a good character:** from the front, in profile, and a close-up of the face. The other pictures are up to you.
- **For clothes, vary them.** Four or five different clothes in the same style teach more than the same ones five times. For one exact outfit, load its picture and use [Combining several images](#combining-several-images) instead.
- **Four or five pictures are right for most.** More than seven don't make it better, only slower.
- **Mind the light.** It's what a RefMod passes on most strongly. Four or five overly bright pictures make every image look as if it was taken with a direct flash. For a style, choose pictures with the light you want. For a character, choose even, soft light, or different light in each picture, and say in your prompt what light the image should have.
- **A light slider of your own.** What a RefMod passes on most strongly is light, so make one just for that: put in four or five different overexposed pictures, choose **Light**, and its slider sets how much of that light your image gets. Below 1, every step takes twice as long. The same works for candlelight, neon or fog.
- **Different clothes?** Say so in the prompt: `wearing a red raincoat`.
- **New hair or clothes for someone you have already?** Load their image, choose **Edit**, and click the card of the hairstyle or the clothes.
- **Together with your own images.** You can load images to edit as well. They come first, and together there can be 10.
- **Change or delete one** with the pencil that appears on its card.
- **Enhance prompt** works together with a RefMod. It leaves out what the RefMod already shows, such as the face or the light. If your prompt names pictures by their number, or you edit a loaded image, your words go to the model as they are.

**The same person several times?** If you see your evil clone, roll with it: some seeds put the same character in twice, and a new seed gets rid of them. It also helps to describe one person, with their hair and what they wear. When the prompt leaves that open, the model may take each of your pictures for someone else.

**RefMods from ComfyUI.** Choose a RefMod file under New RefMod, or drop it on the window. The app makes a copy and leaves yours as it is. It opens all that have their pictures inside, such as those for Qwen Image 2.1. Those for Krea 2 only have tiny copies in them, so make a new one from the original pictures.

**The other way round.** Yours are in `user\refmods`, one file for each, so you can copy and share them. After its first image with Qwen Image 2.1, a RefMod can be opened by Nougan's nodes for that model too. The pictures are inside the file, so whoever gets it can see them.

### Masks: only what counts

Whatever is in your pictures can end up in your images: a collar, a sign on the wall, a yellow sweater below the new jacket. A mask keeps it out.

1. Open the RefMod with the pencil on its card, or make a new one.
2. Click **Find the face and hair**. The app makes a mask for every picture by itself. The first time, it fetches a small model by Google, 16 MB.
3. Click **Save**.

What is in the mask belongs to your character and comes along every time, such as a moustache, a scar or glasses. Everything else is up to the prompt.

- **Other hair?** Click **Face only** instead, and describe the hair in your prompt or the **Character** panel. If neither says anything, the model makes some up.
- **Something is missing or too much?** Click **Change the mask** and use the brush, without the collar. Masks you made yourself stay as they are.
- **An animal, a thing or a mannequin?** The model only knows people. Click **Paint what to take** and paint it yourself.
- **Hairstyles and clothes:** the button finds only the hair or the clothes.
- **Masks from training tools** work too: if `photo-masklabel.png` lies beside `photo.jpg`, white where it counts, it comes along when you add the photo.
- **The face is small in the picture?** Click **Frame the face** first and draw a frame around it.
- **Pose and light** can still come along from what is in the mask. Say in your prompt what the character does and what the light is like.

## LoRAs

A LoRA is a small file that teaches a model a style, a person or a trick. Put them in one of your model folders, and you can choose them in the **LoRA** line. It only offers the ones made for the model you have chosen.

Click **Add** and pick one, or several. The slider sets how strongly it changes the image. 1 is usual. Go lower if it takes over. Some LoRAs are made to be sliders themselves, such as young to old, and take much more, or less than 0 for the other direction. Click the number beside the slider and type anything from -15 to 15.

Some LoRAs are there for speed, with names like "turbo" or "8 steps". When the name says how many steps it needs, Artmancer sets them for you. Use only one of these, and none with a model that is a turbo already.

Some LoRAs also need a trigger word: the word or phrase from their page that calls up what they teach. Click the pencil beside the LoRA, type it and press Enter. Many LoRAs carry theirs inside, and then it's in the field already. **Find on Civitai**, below the field, looks it up for you if the file is from there, and links its page. It knows the file by its content, so another name doesn't matter. If it was converted, paste the link of its page or its AIR into the field first. When there are several, put commas between them: each one gets its own label above the prompt, and a click switches it on or off. While that LoRA is on, the word shows as a pill at the top of the prompt and is added to the end of your prompt for you. The app remembers it when you take the LoRA off, so it comes back by itself when you add it again.

## Editing an image

This works with **Qwen Image 2.1** and **FLUX.2 Klein**. **Krea 2** can edit too, with a LoRA made for that, such as [Identity Edit by conradlocke](https://huggingface.co/conradlocke/krea2-identity-edit). Choose the LoRA first, and **Edit** appears as soon as you load an image. Krea 2 takes up to two images: first the place, then who or what goes there. Check the licence on the LoRA's page, because version 2 is not for commercial use.

1. Click **Load image** beside Reference, or drop an image on the window. For one you made here, right-click it and choose **Use as reference**.
2. Leave it on **Edit**. If you see **Edit it with Qwen Image 2.1** instead, click that: your present model can't change images, and this one can.
3. Write what should change: `Change the night into a sunny morning. Keep everything else.`
4. Press Generate.

The original is never changed. The result is a new image. Saying what should stay helps.

**Changing one of several images.** You don't need to start over:

- **Replace:** drop a file onto its small picture, or right-click it and choose **Replace from a file…** or **Replace with the copied image**. Its name in the prompt stays.
- **Swap:** drag one small picture onto another, or right-click and choose **Move left** or **Move right**. The names in your prompt move with their pictures.
- **Size:** replacing or moving images keeps the size you chose. **Use image 1's shape** below the images changes it to suit the first one.
- **Paste a new one:** right-click **Load image** or the plus and choose **Paste the copied image**.

**Moving someone to another place?** Describe the pose too: `The same person sitting upright on a chair in a cafe, both hands around a cup`. What you don't mention stays as it was, so a hand that leaned on a fence may end up in the middle of a table.

Three rules help most of the time:

- **Looks funky? Roll again.** Editing is harder than making a new image, and the first try isn't always right. Press Generate once more: the next one is often fine.
- **Not enough room? Make the room.** If someone barely fits into an upright image, pick a wide shape after loading it. The model then adds the rest of the scene by itself.
- **Not enough details? Upscale and roll again.** In a small image, small things have only a few pixels. Edit the upscaled one, and there is room for stitches, letters and fingers.

While you edit, your words go to the model exactly as you write them, without Enhance prompt.

## Remixing an image

**Edit** follows an instruction. **Remix** is what many know as image to image: the app covers your image with noise and paints it again with your prompt. It works with **every model**, without an editing LoRA.

1. Load an image and choose **Remix** below it.
2. Describe the whole image you want, not only the change: `a watercolour of an old car in a lake at night`.
3. Set **Denoise** and press Generate.

**Denoise** decides how much may change:

| Denoise | What happens |
|---|---|
| Up to 0.35 | As little as possible changes: texture, light, small details |
| 0.4 to 0.5 | The same things in a new look: a photo turns into a painting |
| 0.55 to 0.65 | The composition stays, but faces, people and things can become new ones. A good start is 0.6 |
| 0.7 to 0.75 | The composition changes too. Rough shapes and colours stay |
| 0.8 to 0.95 | Hardly a trace of the old composition: a new image with the same idea |
| 1 | Nothing stays, as without the image |

Every model reacts a little differently, so try two or three values with the same seed. The new image takes the shape of yours. A style, a LoRA and Upscale work here too.

## Combining several images

Put a person into another place, or dress someone in the clothes from another image.

| Model | Images in one edit |
|---|---|
| Qwen Image 2.1 | Up to 10. The best one for this |
| FLUX.2 Klein | Up to 10 |
| Krea 2 with an editing LoRA | Two: first the place, then who or what goes there |
| MOSS-Image and Z-Image | None |

1. Load the first image. The new one starts out with its shape, so begin with the place or the main image. You can pick another shape afterwards: click the large yellow size.
2. Click the **plus** beside it for each of the others. They get the numbers 2, 3 and so on.
3. Call them by their names in your prompt. Click an image to put its name there:

   `Put the woman from <image_2> into <image_1>, standing in the middle of the room, warm evening light`

4. Press Generate.

- **Works with things, too.** Give someone a toy, a hat or a guitar from another image, and say what the hands do: `hugging the plushie from <image_2> with both arms`.
- **Say what comes from which image.** `The dress from <image_2>` works better than "use both images".
- **Every image should have a job.** Leave out those you don't mention.
- **Fewer is easier.** With two or three images the details survive best.
- **More than two with Krea 2?** Go in steps: combine two, right-click the result, choose **Use as reference**, and add the next one with the plus.
- **Give people a real spot.** "Sitting" needs a seat that is in the image: `sitting on the chair at the left table`. Otherwise they sit on air. If someone comes out too large for the room, add `seen from head to toe`.

## Changing only a part

![The window to paint in, with yellow stripes over the part that will change](pictures/manual/paint.jpg)

When everything else has to stay exactly the same, paint over the part that should change. Load an image as above and click **Paint what changes**, or right-click an image and choose **Change a part…** This is inpainting, and it works with every model: those that can't edit do it with **Remix**. Then describe what the painted part shows, and set with **Denoise** how much of the old may shine through.

1. Paint over the part. Go a little beyond its edge.
2. Click **Done**.
3. Write what the painted part should become, such as `a red scarf`, and press Generate.

- **Brush, Eraser, Lasso:** the lasso fills whatever you draw a line around. The right mouse button erases.
- **Invert** swaps the two: what you painted stays, and the rest changes.
- **Close-up** gives small things like hands, faces and text more detail. Switch it off when the change depends on something far away in the image.
- **Soft edge** sets how far the new part fades into the old one.

With **Upscale** off, the result has the same size as your image, and outside the paint and its soft edge nothing changes. With it on, the image gets larger, and new details in the paint get finer, too.

### In two steps

One sentence rarely gets everything right. Do the large change first and the details after it:

1. Combine the images: `The woman from <image_1> is hugging the plushie from <image_2>`. Roll again until you like it.
2. Right-click the result, choose **Change a part…**, paint over the plushie's belly and write `The plushie has a red heart on its belly`.

The second step can't spoil the first one, and you can add as many steps as you like. **Upscale** in the first step is worth it: a larger image has more pixels for small things, such as the stitches around the heart. After that it is up to you: every step with Upscale on makes the image larger again.

## Studio: build a scene

*For when you know exactly what goes where.* Canvas makes an image from words. In Studio you put the scene together first, and a model turns it into one image. **Canvas** and **Studio** are at the top, beside the logo. Studio needs FLUX.2 Klein or Qwen Image 2.1. Mannequins with a RefMod or a LoRA, and taking things out of a picture, need an NVIDIA card.

### Your first scene

The easiest way is a person from a photo:

1. Choose **Add**, **Image**, or drop a picture on the window. The first one is the background. **Add**, **Background** makes one from words.
2. Add a photo with a person, click it, and choose **Cut out**, **Remove background**. Drag them into place.
3. Should they become one of your characters? Choose a **RefMod** or a **LoRA** at the right. Pose and clothes stay.
4. If you like, write below what the whole scene is: `a woman waits on a rainy street at night, a photograph`.
5. Press **Blend**.

![Studio: a woman in a green raincoat, cut out of her photo, stands in front of a neon city. Her layer is picked in the list at the right](pictures/manual/studio-cut.jpg)

Take a **mannequin** instead if you want a pose from another picture, or one that you make yourself: **Add**, **Mannequin**, say at the right who it is, such as `a woman in a red coat`, and pull its joints. Both can be in one scene.

Everything keeps its place, its size and its pose. **New scene**, beside Blend, does the opposite: your layers only show who and what is in it, and your words say what happens.

**Medium** is what the whole image is made with: a photograph, an oil painting, a watercolour, a pencil drawing, clay and more. It is made in the last step, so the people change along with the place. A style can come on top: oil painting with a style of warm light gives you just that. **As it is** leaves the image alone.

A **style** comes last: the scene is put together first, everybody becomes who they are, and then the finished image gets its style. With several styles, only that last step is made for each. **Add the style**, on a finished image, does only that step.

**Upscale**, beside the style, makes each finished image larger and sharper, once everybody in it is done. A finished image has its own **Upscale** button, too, so you can look at it first.

### Pictures

- **Cut out** keeps a part of a picture: a person, the face and hair, whatever stands out, what you click on, or what you paint.
- **RefMod** and **LoRA**, on a person you cut out: they become one of your characters, and keep their pose, their clothes and whatever they hold. Only the face, the hair and the skin are painted anew. No mannequin needed. If one of the two is a real person, ask them first.
- **Take out** removes people or things, and carries on the background behind them. Go over shadows and loose hair with the brush, too. If a large place looks soft, **Sharpen what was painted**, in the same menu, lets the image model go over it once more.
- The list at the right says what is in front of what. Drag a layer up or down.

### Mannequins

- **Pose** has cards with poses. Keep your own there, or take a pose from a photo. **Turn its people into mannequins**, on a picture, puts one over each person. It gets their proportions, too: how wide the shoulders are and how long the arms and legs. The hands come along: how the wrist is bent and what each finger does. Hands that can't be seen well stay relaxed. The look on the face comes along as words in the **Face** line, which you can change or empty.
- **Left hand** and **Right hand** set the fingers and turn the palm. To bend a wrist, pull the dot at the knuckles.
- **RefMod**, **Wears** and **LoRA** make it one of your own characters. That takes one more step after the blend. FLUX.2 Klein keeps the pose best.

### Ground, walls and objects

![Studio: one mannequin sits on a park bench and another runs past a mossy wall, with a neon city behind them](pictures/manual/studio.jpg)

**Add** also has a floor, walls and simple shapes in 3D, or draw them with four clicks. Mannequins stand on them. The model draws the shadows itself, so that they fit the light of the place. **Sun**, in the ground's panel, gives it hard ones from the upper left. Say what each one is, such as `a mossy stone wall` or `an old wooden bench`.

**Render** then finishes that one part. Not the wall you wanted? Change the words and press **Render again**, and nothing else changes. Finished parts are saved with the scene. The mannequins stay grey until you blend, so that everybody is painted into the finished scene.

**STYLES**, **CHARACTER** and **REFMODS** below the canvas are drawers. Click a mannequin, open one, and choose a card for it. In CHARACTER, **Give to** puts the person or the outfit on the mannequin. Styles are for the whole image. Click the button again, or press **Esc**, and the drawer slides back.

**Model** below the canvas is the file that makes the whole image. **Model** beside a wall, the ground or an object is the one for Render.

**Add**, **Background** makes the place behind everything. Write what it is, such as `a quiet street in Kyoto after rain`, or choose one from **Place**, the list of the Character panel, and press **Render**. Not the right one? Press **Render again**. If you have a ground, its horizon is asked for at the same height. A picture that was the background before is only hidden.

**Image…** lays your own picture on a wall or the ground, such as a ready-made texture. **Tile** sets how wide one copy of it is, so stones and bricks get their real size. **Repeat** is for seamless textures, and **Mirror** hides the edges of a photo.

**Look around** by dragging the ground, the background or an empty place, or with the right mouse button anywhere. The middle button goes aside, and the wheel goes nearer once you are away from the shot. To move the background picture itself, pick it in the list and drag it, also over somebody who stands in front of it. A click without a drag picks what is under the pointer again.

The **lock** beside the eye keeps a layer as it is: on the canvas it can't be moved, turned, posed or deleted, and clicks go through it to what is behind. You can still pick it in the list, describe it and render it.

With **Camera** on, every drag moves only the camera. Your image keeps its own camera until you choose **Use this view**.

### Style and light

**Style** takes one or more styles, each with its own strength. You get one image for each with the same seed, or one image with all of them mixed. **Light** says whether people and things keep the light of their own photo or take that of the background. With Qwen Image 2.1 this is a step of its own for scenes with cut-outs, so they take a little longer. **As it is** leaves it out.

### Recipes

**RECIPES**, beside LAYERS, keeps what worked. **Save this scene as a recipe** makes a card with your last image on it. A click brings back everything: layers, poses, characters, words, styles, light and model.

The button to save at the top keeps only the scene, also as JSON, a text file that other programs can read. The names of your RefMods are in it, so look before you share one.

### Splicer: a new face (beta)

*Still being worked on. Skin can look too smooth, and an angle can go wrong. Make that one again, or leave it out.*

The Splicer makes a person who doesn't exist, from parts of several faces. It is the first card in RECIPES.

1. **Add faces**: two to four close-ups, seen from the front. Glasses, beards and hair over the face get in the way. If somebody looks to the side, **From the front** below the picture makes a frontal close-up, and the parts come from that one. What your picture doesn't show, such as the far cheek, is invented. **Original** brings your picture back.
2. Click whose skin and hair, brows, eyes, nose, lips and jaw you want. **Surprise me** chooses for you.
3. **Splice** makes a real portrait of it. Qwen Image 2.1 keeps the face best.
4. **Make the other angles**, then look at each. **Make again** tries once more, and **Leave out** drops one that went wrong.
5. **Save as RefMod**. Your new person is now in your RefMods, for mannequins and for Canvas.

If a face belongs to a real person, ask them first.

**Enhance**, beside the words, turns a few words into a full description of the scene. It reads what you wrote about each layer, but doesn't look at the pictures, so say what the background is. The arrow below it brings your own words back.

## Upscaling

Switch on **Upscale** to make every new image larger and sharper. It needs an upscaler from the Downloads page: SeedVR2 7B or Kandinsky ImageSR 2.0.

- 2× is the usual choice. Up to 8× is possible, but very large images take long and may be too much for your card. If it fails, you keep the normal image.
- **Photo** suits most images, **Illustration** drawings and clear lines. They are SeedVR2 7B and SeedVR2 7B sharp, and the choice appears when you have both.
- **Kandinsky** makes images 2 or 4 times as large. With **Creativity**, from 0 to 8, you choose how much detail it may invent. 4 is usual. Take 0 to 2 for small writing and for faces that must stay the same, and more for a soft or poor image. The same image and number always give the same result.
- **Strength** sets how much of the upscaler's work gets into your image. The rest is your image as it was, only larger. 1.00 is all of it, which is often too sharp, so SeedVR2 starts at 0.70 and Kandinsky at 0.80. Take less when the result looks too sharp, or shows things that were not there. Each upscaler remembers its own value.
- For an image you already have, right-click it and choose **Upscale**.

To save time, look for a good image with Upscale off, then upscale only that one. **Preview**, then **Compare**, shows before and after of an image you have just upscaled.

## Several images at once

**Batch** sets how many images one press of Generate makes: click 1, 2, 4, 8 or 20, or type any number up to 100 below. The **dice** beside it gives every image another random style, from those the Styles panel shows: all, your favourites, or what you searched for. With a **Fixed** seed all of them keep that seed then, so you can compare styles. They are made one after another, so they need no more graphics memory than one. All of them use the prompt and settings from when you pressed the button, and each gets its own seed. With a **Fixed** seed, the number goes up by one each time. If the Character panel makes someone new for every image, that happens here too. **Stop** ends them all, and finished images are kept.

A strip below the picture fills up with the finished ones. Stop when you see that the prompt goes the wrong way. Click one to look at it while the others are made, and click the one with the stripes to go back to watching. When all are done, choose the best one: **Keep only this one** moves the others of the batch to the Recycle Bin, after asking once more.

## Gallery and saved images

![The gallery with six images](pictures/manual/gallery.jpg)

Every image is saved by itself in the `output` folder, so you can't forget to save one. The gallery shows all of them, newest first.

- **Click** an image to see it large. Double-click the large one for a preview with zoom.
- **Info** shows how it was made: model, LoRAs, seed, size and prompt.
- **Try again** in the right-click menu makes a new image from the same prompt.
- **Use prompt** puts its prompt back in the box.
- **Save as** makes a copy wherever you want.
- **Delete** moves it to the Recycle Bin, so you can get it back.

> [!NOTE]
> The prompt and the settings are written into each PNG file, also into copies made with Save as. If you share the file itself, others can read them. **Copy** in the right-click menu takes only the picture.

## Advanced

The switch beside the model has two sides:

- **Zen** shows only what an image needs. The app sets steps, guidance and the rest to what suits your model, and gives every image a new seed.
- **Advanced** shows everything: model files, steps, guidance, seed, variety, prompt boost, and how strong the upscaler is.

What you set in Advanced mode is kept while you are in Zen mode, but doesn't count there. LoRAs and VSF are the exceptions: they are in both modes. Zen shows the LoRA line if you have any for your model, and a small VSF switch below the prompt for what the image should not have.

**Steps.** More steps take longer and aren't always better.

| Model | Steps |
|---|---|
| Krea 2 Turbo, Qwen Image 2.1 Turbo, Z-Image Turbo | 8 |
| FLUX.2 Klein | 4 |
| MOSS-Image | 50, or 4 to 8 with a turbo LoRA |
| Qwen Image 2.1, not turbo | 25 to 40 |
| Z-Image, not turbo | 30 to 50 |
| FLUX.2 Klein base | 50 |

**Guidance.** How hard the model is steered towards your prompt. Turbo models and FLUX.2 Klein want 1, which means off. Anything higher takes twice as long. Krea 2 doesn't have it.

**Negative prompt.** What the image should not have, such as `text, watermark`. The line appears below your prompt when Guidance is above 1, because guidance is what steers away from it. So it's there from the start for MOSS-Image, the normal Z-Image and the base models of FLUX.2 Klein. Qwen Image 2.1, Krea 2 Turbo, turbo models and turbo LoRAs can't use one, because they work without guidance. Most of them have VSF instead, see below. While VSF is on, it takes the place of the negative prompt.

**VSF.** For Qwen Image 2.1, Krea 2, Z-Image and MOSS-Image, also the turbo ones. FLUX.2 Klein doesn't listen to it, so it has no VSF. Switch it on below your prompt and write what the image should not have, with commas between: `apple, text`. It takes no extra time. The slider sets how hard the model stays away from it: more of it also changes more of the rest, so start at 3 and raise it only until the thing is gone. Some things need about 12. Each word is pushed away on its own: to avoid photos write `photo`, not `realistic drawing`, or drawings go as well. To avoid one thing more than the others, give it a weight: `apple:1.4, text`. It can only say what you don't want, so name in the prompt what should be there instead: `in a ruined city` fills a background better than `empty background` in VSF alone, and both together work best. The name is short for Value Sign Flip. Enhance prompt reads these words too, and leaves them out of what it writes.

**Seed.** The number an image grows from. **Random** gives a new image every time. **Fixed** makes the same image again when the prompt, size and everything else stay the same, which is good for trying out one change at a time. The small sign beside the number is the seed as a picture, so you can recognise it.

**Variety,** with Krea 2 and Z-Image. How much images from the same prompt differ. 1 is balanced, and 0 turns it off.

## Keyboard

| Keys | |
|---|---|
| Ctrl+Enter | Generate |
| Ctrl+G | Gallery |
| Ctrl+L | Styles |
| Ctrl+K | Character |
| Ctrl+R | RefMods |
| Ctrl+B | Hide or show the choices |
| Ctrl+J | Hide or show the prompt |
| F11 | Full screen |
| Esc | Close the gallery, a preview or a window |

On Windows 11 the window is dark glass, and your desktop shines through it, blurred. Maximised or on full screen it is solid. If you prefer it solid always, switch off Glass in Settings, About.

While you paint: **B** brush, **E** eraser, **L** lasso, **[** and **]** or Shift and scrolling for the size, scrolling to zoom, **Space** to move, **Ctrl+Z** and **Ctrl+Y** to undo and redo, **Esc** when you're done.

In Studio: **Ctrl+0** shows the whole canvas, **Ctrl+1** shows it at 100%, **Ctrl+S** saves the scene, **Ctrl+D** copies a layer, **Delete** removes it, **Ctrl+Z** and **Ctrl+Y** undo and redo.

## Where everything is, and updating

Everything is in the folder you unzipped:

| | |
|---|---|
| `output` | Your images |
| `models` | What the app downloaded |
| `user\settings` | Your settings |
| `user\refmods` | Your RefMods, one file for each |
| `user\prompts` | Your own instructions for Enhance prompt |
| `user\logs` | The log, for reporting problems |

If Artmancer isn't allowed to write in its folder, for example under Program Files, it uses `%APPDATA%\Artmancer` instead.

**Updating.** Artmancer never updates itself. When a new version is out, it says so beside its name at the top. Click there to read what's new, then choose **Update now** or **Later**. Later asks again in a week. **Check for updates**, in Settings, looks right away.

To know that, it asks GitHub for the newest version number at the start. Nothing about you or your images is sent, though GitHub sees your internet address, as every website does. **Look for a new version at the start**, in Settings, About, turns it off. While it updates, Settings show how far it is. After the download it unpacks for up to a minute or two. When it says that the new version is in place, press **Start it now**. Your images, models and settings stay, and the files it replaced are kept in `user\update\before`. To go back, close Artmancer and copy them over the new ones.

By hand works too: close Artmancer, unzip the new version, and copy its files over the old ones. That's also the way when it lies in a folder it may not write to.

**Removing it.** Delete the folder. Take your images and models out first.

## If something goes wrong

**"Your graphics card ran out of memory."** Close other programs that use the graphics card, such as games, ComfyUI or a browser with videos. Then try a smaller size, or fewer times under Upscale.

**It's very slow.** The first image after changing the model always is. After that, look at the steps in Advanced mode. MOSS-Image without a turbo LoRA takes 50, for example. Models on a hard disk also take much longer to load than on an SSD.

**A model doesn't show up.** Settings, Folders says what was found and what is missing. It has to be a `.safetensors` file of one of the models above. Other models, such as SDXL or FLUX.1, don't work in Artmancer.

**It says a library was not found.** Unzip all files into one folder, and don't move `Artmancer.exe` out of it. If it names `nvcuda.dll`, install NVIDIA's current driver.

**"No NVIDIA card" beside the version number.** Point at it, and it says why. AMD and Intel cards don't work yet.

**The images look rough or overcooked.** You may have two things for few steps at once, such as a turbo model and a turbo LoRA. Take one off. Lowering LoRAs, the style or Prompt boost can help too.

**The bottom of an image repeats itself.** It's too large for that model. Make it smaller and use Upscale.

**Hands, faces or letters are wrong.** Try another seed first. Then paint over the part and let the model make it again, with Close-up on.

**Anything else:** [tell me about it](https://github.com/0velia/artmancer/issues/new/choose). Please say which graphics card you have and add the log, `user\logs\log.txt`. If you've started the app again since, take `log-before.txt`. The log holds the names of your folders and files, so read it before you post it.
