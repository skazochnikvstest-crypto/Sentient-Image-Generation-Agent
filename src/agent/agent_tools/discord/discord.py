import discord
import logging
import io
import base64
import aiohttp
from dotenv import load_dotenv
import os
import random
import asyncio
from .discord_config import DiscordConfig

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logging.basicConfig(format="%(levelname)s: %(message)s")


class Discord(discord.Client):
    def __init__(self, token, model):
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)

        logger.info("[DISCORD] Initializing Discord client...")
        self.token = token
        self.model = model
        self.config = DiscordConfig()
        self.image_queue = asyncio.Queue(maxsize=50)

        fireworks_api_key = os.getenv("FIREWORKS_API_KEY")
        self.fireworks = None
        if fireworks_api_key:
            self.fireworks = fireworks_api_key
            try:
                async def check_key():
                    async with aiohttp.ClientSession() as session:
                        async with session.get(
                            "https://api.fireworks.ai/inference/v1/models",
                            headers={"Authorization": f"Bearer {fireworks_api_key}"}
                        ) as response:
                            if response.status != 200:
                                logger.warning(f"[DISCORD] Fireworks API key check failed: {response.status}")
                            else:
                                logger.info("[DISCORD] Fireworks API key validated")
                asyncio.run(check_key())
            except Exception as e:
                logger.warning(f"[DISCORD] Fireworks API key validation error: {e}")
        else:
            logger.warning("[DISCORD] Fireworks API key not provided. Image generation disabled.")

    def run(self):
        logger.info("[DISCORD] Starting Discord client...")
        super().run(self.token, log_level=logging.WARNING)

    async def on_ready(self):
        logger.info(f"[DISCORD] Connected to discord bot {self.user.name} with id {self.user.id}.")

    async def generate_image_prompt(self, user_description):
        STYLES = [
            "in cyberpunk neon art style",
            "as a surreal painting by Salvador Dalí",
            "in the style of Studio Ghibli",
            "as a dark fantasy artwork",
            "with neon vaporwave aesthetics",
            "in pixel art style",
            "as a renaissance oil painting",
            "in futuristic sci-fi concept art style",
            "as a mystical tarot card illustration",
            "in hyper-realistic 3D render style"
        ]

        EXTRA_DETAILS = [
            "with glowing crystals in the background",
            "under a dramatic thunderstorm sky",
            "surrounded by floating holograms",
            "with shattered glass shards in the air",
            "with golden rays of sunlight",
            "in a frozen wasteland with aurora lights",
            "surrounded by cosmic nebula clouds",
            "with reflections in a mirror-like surface",
            "bathed in soft bioluminescent glow",
            "with fractal geometric patterns around"
        ]

        random_style = random.choice(STYLES)
        random_detail = random.choice(EXTRA_DETAILS)
        variation_tag = f"[variation-{random.randint(1000, 99999)}]"

        prompt = f"""
        {self.config.RESPONSE_PROMPT}
        Create a unique, highly detailed prompt for image generation based on: {user_description}.
        Make it suitable for FLUX-1-dev or Stable Diffusion.
        Add strong emphasis on textures, colors, lighting, and creativity.
        This time, describe it {random_style}, {random_detail}.
        Ensure the output is in English. Avoid repeating previous responses.
        {variation_tag}
        """

        try:
            response = self.model.query(prompt)
            return response.strip()
        except Exception as e:
            logger.error(f"Error generating prompt: {e}")
            return f"{user_description}, {random_style}, {random_detail} {variation_tag}"


    async def generate_image(self, prompt_text, retries=2):
        api_key = os.getenv("FIREWORKS_API_KEY")
        if not api_key:
            raise ValueError("Fireworks API key not provided.")

        url = "https://api.fireworks.ai/inference/v1/image_generation/accounts/fireworks/models/flux-1-dev"
        seed = random.randint(0, 4294967295)
        logger.info(f"Using seed: {seed} for FLUX-1-dev")

        for attempt in range(retries + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                            "Accept": "image/jpeg"
                        },
                        json={
                            "prompt": prompt_text,
                            "width": 1024,
                            "height": 1024,
                            "steps": 50,
                            "seed": seed,
                            "safety_check": True,
                            "guidance_scale": 3.5
                        }
                    ) as response:
                        logger.info(f"FLUX attempt {attempt + 1}, status: {response.status}")
                        if response.status != 200:
                            error_text = await response.text()
                            logger.error(f"FLUX API error: {response.status} - {error_text}")
                            if attempt < retries:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            return await self.generate_image_sd(prompt_text, retries)
                        
                        content_type = response.headers.get('content-type', '')
                        if 'image/' in content_type:
                            image_data = await response.read()
                            logger.info(f"Received binary image data: {len(image_data)} bytes")
                            return image_data
                        else:
                            try:
                                data = await response.json()
                                logger.info(f"JSON response keys: {list(data.keys()) if isinstance(data, dict) else 'not dict'}")
                                
                                image_data = None
                                for key_path in [
                                    ['data', 0, 'url'],
                                    ['images', 0, 'url'], 
                                    ['image'],
                                    ['url'],
                                    ['data', 0, 'b64_json'],
                                    ['images', 0, 'b64_json']
                                ]:
                                    try:
                                        current = data
                                        for key in key_path:
                                            if isinstance(key, int):
                                                current = current[key]
                                            else:
                                                current = current[key]
                                        
                                        if current and isinstance(current, str):
                                            if current.startswith("data:image"):
                                                base64_image = current.split(",")[1]
                                                image_data = base64.b64decode(base64_image)
                                                break
                                            elif len(current) > 100:
                                                try:
                                                    image_data = base64.b64decode(current)
                                                    break
                                                except:
                                                    continue
                                    except (KeyError, IndexError, TypeError):
                                        continue
                                
                                if image_data:
                                    logger.info(f"Successfully decoded image data: {len(image_data)} bytes")
                                    return image_data
                                else:
                                    logger.warning(f"No valid image data found in JSON response: {data}")
                                    return await self.generate_image_sd(prompt_text, retries)
                            except Exception as json_error:
                                logger.error(f"Failed to parse JSON response: {json_error}")
                                raise Exception("Invalid response format")
                    
            except Exception as e:
                logger.error(f"FLUX attempt {attempt + 1} failed: {e}")
                if attempt < retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                return await self.generate_image_sd(prompt_text, retries)

    async def generate_image_sd(self, prompt_text, retries=2):
        api_key = os.getenv("FIREWORKS_API_KEY")
        url = "https://api.fireworks.ai/inference/v1/image_generation/accounts/fireworks/models/stable-diffusion-xl-1024-v1-0"
        seed = random.randint(0, 4294967295)
        logger.info(f"Using seed: {seed} for Stable Diffusion XL")
        
        for attempt in range(retries + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        url,
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json"
                        },
                        json={
                            "prompt": prompt_text,
                            "negative_prompt": "blurry, low quality, distorted, deformed, ugly, human, motorcycle, forest, autumn, text, watermark, artifacts, noise, overexposed, underexposed",
                            "width": 1024,
                            "height": 1024,
                            "steps": 100,
                            "seed": seed,
                            "safety_check": True,
                            "guidance_scale": 12.0
                        }
                    ) as response:
                        logger.info(f"SD attempt {attempt + 1}, status: {response.status}")
                        
                        if response.status != 200:
                            error_text = await response.text()
                            logger.error(f"SD API error: {response.status} - {error_text}")
                            if attempt < retries:
                                await asyncio.sleep(2 ** attempt)
                                continue
                            raise Exception(f"SD API error: {response.status} - {error_text}")
                        
                        content_type = response.headers.get('content-type', '')
                        
                        if 'image/' in content_type:
                            image_data = await response.read()
                            return image_data
                        else:
                            data = await response.json()
                            logger.info(f"SD JSON response: {list(data.keys()) if isinstance(data, dict) else 'not dict'}")
                            
                            for key_path in [
                                ['data', 0, 'url'],
                                ['images', 0, 'url'],
                                ['image'],
                                ['url']
                            ]:
                                try:
                                    current = data
                                    for key in key_path:
                                        if isinstance(key, int):
                                            current = current[key]
                                        else:
                                            current = current[key]
                                    
                                    if current and isinstance(current, str):
                                        if current.startswith("data:image"):
                                            base64_image = current.split(",")[1]
                                            return base64.b64decode(base64_image)
                                        elif len(current) > 100:
                                            try:
                                                return base64.b64decode(current)
                                                break
                                            except:
                                                continue
                                except (KeyError, IndexError, TypeError):
                                    continue
                            
                            raise Exception(f"No valid image found in SD response: {data}")
                        
            except Exception as e:
                logger.error(f"SD attempt {attempt + 1} failed: {e}")
                if attempt < retries:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise Exception(f"SD generation failed after retries: {str(e)}")

    async def process_image_queue(self):
        while not self.image_queue.empty():
            message = await self.image_queue.get()
            try:
                user_input = message.content[7:].strip()
                if not user_input:
                    await message.channel.send("Describe what to generate: !image [description]")
                    continue

                await message.channel.send("🤖 Dobby generates a unique prompt for the image...")
                image_prompt = await self.generate_image_prompt(user_input)
                await message.channel.send(f"📝 Prompt: {image_prompt}")

                await message.channel.send("🖼️ Generating an image... (20-60 seconds for high detail)")
                
                image_data = await self.generate_image(image_prompt)
                buffer = io.BytesIO(image_data)
                file = discord.File(buffer, filename="dobby_generated_image.png")
                await message.channel.send("🎨 Image by Dobby!", file=file)
                
            except Exception as e:
                logger.exception(f"Image generation error: {e}")
                await message.channel.send(f"❌ Error generating image: {str(e)}")
            finally:
                self.image_queue.task_done()

    async def on_message(self, message):
        logging.info(f"[DISCORD] Message received: {message.content}")
        if message.author == self.user:
            return

        if message.content.startswith("!image"):
            await self.image_queue.put(message)
            await self.process_image_queue()
            return

        prompt = f"{self.config.RESPONSE_PROMPT} {message.content}"
        try:
            response = self.model.query(prompt)
            logging.info(f"[DISCORD] Response: {response}")
            await message.channel.send(response)
        except Exception as e:
            logging.exception(f"[DISCORD] Error responding to message {message.id}. {e}")
            await message.channel.send("❌ Error processing request.")