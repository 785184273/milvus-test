import dotenv from 'dotenv'
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node'
import path from 'path'

// 从项目根目录读取 .env，统一管理 API Key、模型名和 Milvus 连接参数。
const envPath = path.resolve(import.meta.dirname, '../.env')

dotenv.config({
  path: envPath
})


const COLLECTION_NAME = 'ai_diary'
const VECTOR_DIM = 1024

// 用于生成最终回答的对话模型（高温度让语言风格更自然、温暖）。
const model = new ChatOpenAI({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  temperature: 0.9
})

// 用于把问题转成向量，供 Milvus 相似度检索使用。
const embedding = new OpenAIEmbeddings({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  dimensions: VECTOR_DIM
})

// Milvus 向量数据库客户端（本地默认端口 19530）。
const client = new MilvusClient({
  address: 'localhost:19530'
})

// 将自然语言问题转为向量。
const getVector = async (text) => {
  return await embedding.embedQuery(text)
}


/**
 * 日记检索：将问题向量化后，在 Milvus 中召回最相关的 k 条日记。
 */
const retrieveRelevantDiaries = async (question, k = 2) => {
  try {
    // 生成问题向量
    const questionVector = await getVector(question)

    // 在milvus中搜索相似的日记
    const searchResult = await client.search({
      collection_name: COLLECTION_NAME,
      metric_type: MetricType.COSINE,
      data: questionVector,
      limit: k
    })

    return searchResult.results || []
  } catch (err) {
    console.log('日记检索时出错: ', err.message)
    return []
  }
}


/**
 * RAG 主流程：
 * 1) 检索相关日记
 * 2) 构建上下文
 * 3) 组装提示词并调用 LLM 生成回答
 */
const answerDiaryQuestion = async (question, k = 2) => {
  try {
    console.log('='.repeat(80))
    console.log('问题：', question)
    console.log('='.repeat(80))

    // 1.检索相关日记
    const retrievedDiaries = await retrieveRelevantDiaries(question, k)

    if (!retrievedDiaries.length) {
      console.log('未找到相关日记')
      return '抱歉，我没找到相关的日记内容'
    }

    // 2. 打印检索到的日记及相似度
    retrievedDiaries.forEach((diary, i) => {
      console.log(`\n[日记 ${i + 1}] 相似度: ${diary.score.toFixed(4)}`)
      console.log(`日期: ${diary.date}`)
      console.log(`心情: ${diary.mood}`)
      console.log(`标签: ${diary.tags?.join(', ')}`)
      console.log(`内容: ${diary.content}`)
    })

    // 3. 构建上下文
    const context = retrievedDiaries
      .map((diary, i) => {
        return `[日记 ${i + 1}]
    日期: ${diary.date}
    心情: ${diary.mood}
    标签: ${diary.tags?.join(', ')}
    内容: ${diary.content}`
      })
      .join('\n\n━━━━━\n\n')

    // 4. 构建 prompt
    const prompt = `你是一个温暖贴心的 AI 日记助手。基于用户的日记内容回答问题，用亲切自然的语言。
      
      请根据以下日记内容回答问题：
      ${context}
      
      用户问题: ${question}
      
      回答要求：
      1. 如果日记中有相关信息，请结合日记内容给出详细、温暖的回答
      2. 可以总结多篇日记的内容，找出共同点或趋势
      3. 如果日记中没有相关信息，请温和地告知用户
      4. 用第一人称"你"来称呼日记的作者
      5. 回答要有同理心，让用户感到被理解和关心
      
      AI 助手的回答:`

    // 5. 调用 LLM 生成回答
    console.log('\n【AI 回答】')
    const response = await model.invoke(prompt)
    console.log(response.content)
    console.log('\n')

    return response.content
  } catch (err) {
    console.error('回答问题时出错:', err.message)
    return '抱歉，处理您的问题时出现了错误。'
  }
}

const main = async () => {
  try {
    // 示例问题，可替换为命令行输入或前端传参。
    const question = '我最近做了什么让我感到快乐的事情？'
    console.log('连接到 Milvus...')
    await client.connectPromise
    console.log('✓ 已连接\n')

    console.log('加载collection')
    // 查询前必须先加载 collection 到内存，否则无法检索。
    await client.loadCollection({
      collection_name: COLLECTION_NAME
    })

    await answerDiaryQuestion(question)
  } catch (err) {
    console.log(err)
  }
}

await main()