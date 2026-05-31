import path from 'path'
import dotenv from 'dotenv'
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai'
import { MilvusClient, MetricType } from '@zilliz/milvus2-sdk-node'

const __dirname = import.meta.dirname
dotenv.config({ path: path.resolve(__dirname, '../.env') })

// 集合名称
const COLLECTION_NAME = 'ebook_collection'

// 向量维度
const VECTOR_DIMENSION = 1024

// 实例化嵌入向量模型
const embedding = new OpenAIEmbeddings({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_EMBEDDING_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  },
  dimensions: VECTOR_DIMENSION
})

// 实例化LLM实例
const model = new ChatOpenAI({
  apiKey: process.env.OPEN_AI_API_KEY,
  model: process.env.OPEN_AI_MODEL,
  configuration: {
    baseURL: process.env.OPEN_AI_BASE_URL
  }
})

// 实例化Milvus数据库
const client = new MilvusClient({
  address: 'localhost:19530'
})

/** 获取文本向量 */
const getVector = async (text) => {
  return await embedding.embedQuery(text)
}

/**
 * 检索相关内容
 * @param {string} question 问题
 * @param {number} k 检索结果条数
 */
const retrievalReevantContent = async (question, k = 3) => {
  try {
    // 相关问题向量化
    const vector = await getVector(question)

    const res = await client.search({
      collection_name: COLLECTION_NAME,
      data: vector,
      output_fields: [
        'id', 'chapter_num', 'content'
      ],
      limit: k,
      metric_type: MetricType.COSINE
    })

    return res?.results ?? []
  } catch (err) {
    console.log('内容检索失败')
  }
}

const main = async () => {
  console.log('连接 Milvus...');
  await client.connectPromise;
  console.log('✓ 连接成功');

  const question = '鸠摩智会哪些武功？'

  try {
    console.log('开始加载集合')
    await client.loadCollection({
      collection_name: COLLECTION_NAME
    })
    console.log('集合加载成功')

    console.log('开始检索问题')
    const retrievalResults = await retrievalReevantContent(question)
    if (!retrievalResults.length) {
      console.log('检索')
    }
    console.log('相关问题答案检索成功')

    // 打印检索到的内容和相似度
    retrievalResults.forEach((item, index) => {
      const { chapter_num, content, score } = item;
      console.log('分数 score: ', score)
      console.log('章节 chapter_num: ' + chapter_num)
      console.log('内容 content: ', content)
    })

    // 构建上下文
    const context = retrievalResults.map((item, index) => {
      return `片段: ${index + 1}, 章节: ${item.chapter_num}, 内容: ${item.content}`
    }).join('\n\n============\n\n')

    const prompt = `
      你是一个专业的《天龙八部》小说专家，你对天龙八部的故事剧情和历史背景研究很深入，基于小说内容回答问题，用准确，详细的语言。

      请根据一下《天龙八部》小说片段内容回答问题：

      ${context}

      用户问题：${question}

      回答要求:
      1.如果片段中有相关信息，请结合小说内容给出详细、准确的回答
      2.可以综合多个片段的内容，提供完整的答案
      3.如果片段中没有相关信息，请如实告诉用户
      4.回答要准确，符合任务的情节和任务设定
      5.可以引用原文内容来支持你的回答
    `

    /** 调用LLM生成回答 */
    console.log('【AI 回答】')
    const response = await model.invoke(prompt);
    console.log(response.content)
    console.log('\n')

    return response.content
  } catch (err) {
    console.error(err.message)
  }
}
main()